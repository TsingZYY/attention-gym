# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plain CuTeDSL primitives for sparse gather loads, vectorized FP32 scatter, and race-free
SMEM duplicate-index chaining.

Nothing in this module knows about warpdrive roles, channels, or attention tensor layouts.
Import directly so compile-cache keys only cover the primitives a kernel actually uses.
"""

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint32, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from attn_gym.warpdrive.compat import LayoutEnum

DUP_OWNER_MASK: int = 255
DUP_NEXT_SHIFT: int = 8


@dsl_user_op
def cp_async_16b(
    smem_addr: Int32 | Uint32,
    gmem_ptr: Int64,
    pred: Boolean | Int32,
    *,
    cache_hint: str = ".L2::128B",
    loc=None,
    ip=None,
) -> None:
    """Predicated 16-byte ``cp.async.cg`` with hardware zero-fill when ``pred`` is false.

    Uses ``src_size = pred ? 16 : 0`` so out-of-bounds or sentinel indices zero-fill the 16-byte
    SMEM destination without warp divergence or touching ``gmem_ptr``.
    """
    src_size = cutlass.select_(Boolean(pred), Int32(16), Int32(0))
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_ptr).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global{cache_hint} [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_f32x4(
    ptr: Int64,
    *,
    loc=None,
    ip=None,
) -> tuple[Float32, Float32, Float32, Float32]:
    """128-bit aligned global load of four ``Float32`` values."""
    res_ty = llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()])
    res = llvm.inline_asm(
        res_ty,
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_f32x4(
    ptr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit aligned global store of four ``Float32`` values."""
    llvm.inline_asm(
        None,
        [
            Int64(ptr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_global_add_f32x4(
    ptr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit global FP32 vector atomic add (``red.global.add.v4.f32``)."""
    llvm.inline_asm(
        None,
        [
            Int64(ptr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "red.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def gather_swizzle_bytes(dtype, cols: int) -> int:
    """Swizzle atom width in bytes (128, 64, 32, or 16) matching ``make_gather_smem_layout``."""
    row_bytes = cols * dtype.width // 8
    for atom in (128, 64, 32):
        if row_bytes % atom == 0:
            return atom
    return 16


def make_gather_smem_layout(dtype, rows: int, cols: int, stages: int) -> cute.ComposedLayout:
    """Row-major ``(rows, cols, stages)`` swizzled SMEM layout matching ``tcgen05``/TMA boxes.

    Uses the widest swizzle atom (128B / 64B / 32B) dividing ``cols * sizeof(dtype)`` so
    16-byte ``cp.async`` writes via :func:`swizzled_smem_addr` land in the exact layout
    expected by ``tcgen05`` UMMA descriptors.
    """
    return sm100_utils.make_smem_layout_epi(dtype, LayoutEnum.ROW_MAJOR, (rows, cols), stages)


@cute.jit
def swizzled_smem_addr(
    s_tile: cute.Tensor,
    row: Int32,
    col_elem: Int32,
    stage: Int32 | int = 0,
    *,
    swizzle_bytes: cutlass.Constexpr[int] = 128,
) -> Int32:
    """32-bit shared-memory byte address of ``s_tile[row, col_elem, stage]``.

    Evaluates the inner layout (including multi-box tiling and stage stride) with
    ``cute.crd2idx`` and applies ``Swizzle<B, 4, 3>`` (``B = log2(swizzle_bytes // 16)``) to
    the physical byte address ``base + offset`` so raw 16-byte ``cp.async`` writes match CuTe
    swizzled SMEM pointers and ``tcgen05``/TMA boxes bit-for-bit for any 16-byte-aligned base.
    """
    assert const_expr(s_tile.element_type.width >= 8 and s_tile.element_type.width % 8 == 0), (
        f"swizzled_smem_addr requires byte-addressable element types (got width={s_tile.element_type.width})"
    )
    elem_bytes = cutlass.const_expr(s_tile.element_type.width // 8)
    elem_off = cute.crd2idx((row, col_elem, stage), s_tile.layout)
    phys = Int32(s_tile.iterator.toint()) + Int32(elem_off) * Int32(elem_bytes)
    if cutlass.const_expr(swizzle_bytes == 128):
        phys = phys ^ ((phys >> Int32(3)) & Int32(0x70))
    elif cutlass.const_expr(swizzle_bytes == 64):
        phys = phys ^ ((phys >> Int32(3)) & Int32(0x30))
    elif cutlass.const_expr(swizzle_bytes == 32):
        phys = phys ^ ((phys >> Int32(3)) & Int32(0x10))
    return phys


@cute.jit
def find_sequence_warp(
    cu_seqlens: cute.Tensor,
    num_seqs: Int32,
    token_idx: Int32,
    lane: Int32,
) -> tuple[Int32, Int32, Int32]:
    """32-ary warp-collective binary search on ``cu_seqlens[0..num_seqs]``.

    Returns warp-uniform ``(seq_idx, seq_start, seq_end)`` for the first sequence ``s`` with
    ``cu_seqlens[s + 1] > token_idx`` (or ``(num_seqs, total, total)`` when ``token_idx`` is past
    the last sequence). Every lane in the warp must call this together.
    """
    low = Int64(0)
    high = Int64(num_seqs)
    num_seqs_64 = Int64(num_seqs)
    seq_end = Int32(0)
    while high > low:
        width = high - low
        span = (width - Int64(1)) // Int64(32) + Int64(1)
        offset = Int64(lane) * span + (span - Int64(1))
        boundary = Int32(0)
        hit = cutlass.Boolean(False)
        if offset < width:
            boundary = cu_seqlens[low + offset + Int64(1)]
            hit = boundary <= token_idx
        passed = Int64(cute.arch.popc(cute.arch.vote_ballot_sync(hit)))
        low = low + passed * span
        if span == Int64(1):
            seq_end = cute.arch.shuffle_sync(boundary, Int32(passed))
            high = low
        else:
            high = cutlass.min(low + span, high)
    seq_start = cu_seqlens[low]
    if low >= num_seqs_64:
        seq_end = seq_start
    return Int32(low), seq_start, seq_end


@cute.jit
def build_smem_dup_chain(
    s_idx: cute.Tensor,
    s_chain: cute.Tensor,
    s_has_dup: cute.Tensor,
    tile_k: cutlass.Constexpr[int],
    local_tid: Int32,
    barrier,
    seqlen_k_limit: Int32 | None = None,
    *,
    sync_after: cutlass.Constexpr[bool] = True,
) -> Int32:
    """Lockstep 4x-unrolled SMEM duplicate-index chain (zero bank conflicts).

    For every ``0 <= r < tile_k``:
      - ``s_idx[r]`` holds a nonnegative token index or a masked/OOB sentinel (``< 0``, or
        ``>= seqlen_k_limit`` when ``seqlen_k_limit`` is supplied).
      - ``s_chain[r]`` is packed as ``owner | (next_r << DUP_NEXT_SHIFT)`` where:
          * ``owner == r`` marks the deterministic chain head (and masked entries, which
            scatter callers skip via their own valid-key predicate).
          * ``next_r`` is the immediate next strictly larger row ``j > r`` with
            ``s_idx[j] == s_idx[r]``, or ``tile_k`` if ``r`` is the last occurrence.
      - ``s_has_dup`` has at least ``tile_k // 32`` ``Int32`` entries (one per active warp so
        there is no intra-CTA write race when warps report duplicate detections).

    Uses unaligned ``barrier.sync()`` so subset roles in warp-specialized kernels satisfy
    PTX §9.7.15.1. When ``sync_after=True`` (default), a second ``barrier.sync()`` runs after
    all threads read ``s_has_dup`` so back-to-back calls reusing ``s_has_dup`` cannot WAR-race.
    Pass ``sync_after=False`` only when the caller synchronizes all participating warps on a
    barrier before the next call overwrites ``s_has_dup``.

    Returns non-zero iff any valid key appears more than once in ``s_idx[0:tile_k]``.
    All threads participating in ``barrier`` (at least ``tile_k`` threads, with ``tile_k`` a
    positive multiple of 32 and ``< DUP_OWNER_MASK``) must call this collectively.
    """
    assert const_expr(tile_k > 0 and tile_k % 32 == 0 and tile_k < DUP_OWNER_MASK), (
        f"tile_k={tile_k} must be a positive multiple of 32 and < DUP_OWNER_MASK={DUP_OWNER_MASK}"
    )
    num_flag_warps = tile_k // 32
    if local_tid < Int32(tile_k):
        my_key = s_idx[local_tid]
        owner = local_tid
        next_dup = Int32(tile_k)
        is_valid = (
            (my_key >= Int32(0)) & (my_key < seqlen_k_limit)
            if const_expr(seqlen_k_limit is not None)
            else (my_key >= Int32(0))
        )
        if is_valid:
            for idx in cutlass.range(tile_k, unroll=4):
                same = s_idx[idx] == my_key
                if same & (idx < local_tid) & (owner == local_tid):
                    owner = idx
                if same & (idx > local_tid) & (next_dup == Int32(tile_k)):
                    next_dup = idx
        s_chain[local_tid] = owner | (next_dup << Int32(DUP_NEXT_SHIFT))
        dup_ballot = cute.arch.vote_ballot_sync(owner != local_tid)
        if (local_tid & Int32(31)) == Int32(0):
            s_has_dup[local_tid >> Int32(5)] = Int32(dup_ballot != Uint32(0))
    barrier.sync()
    cta_has_dup = Int32(0)
    for dw in cutlass.range_constexpr(num_flag_warps):
        cta_has_dup = cta_has_dup | s_has_dup[dw]
    if const_expr(sync_after):
        barrier.sync()
    return cta_has_dup
