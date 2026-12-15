from dataclasses import dataclass

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym.warpdrive import (
    Local,
    NamedBarrier,
    OneShot,
    Raster,
    SmemPlan,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor, make_fake_strided_tensor
from attn_gym.warpdrive.primitives.deterministic_reduce import (
    choose_det_num_workers,
    compile_deterministic_reduce,
    reduce_deterministic_accum,
)
from attn_gym.warpdrive.primitives.gather_copy import (
    DUP_NEXT_SHIFT,
    build_smem_dup_chain,
    cp_async_16b,
    find_sequence_warp,
    gather_swizzle_bytes,
    ld_global_f32x4,
    make_gather_smem_layout,
    red_global_add_f32x4,
    st_global_f32x4,
    swizzled_smem_addr,
)

_REQUIRES_SM100 = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive primitives need SM100-family")


def _ft(dtype, shape, align=4):
    return make_fake_compact_tensor(dtype, shape, assumed_align=align)


def test_choose_det_num_workers_bounds():
    assert choose_det_num_workers(0, 148, 1024) == 1
    assert choose_det_num_workers(4, 148, 1024) == 4
    assert choose_det_num_workers(1000, 148, 1024) == 148
    assert choose_det_num_workers(1000, 148, 100, workspace_budget_bytes=1000) == 2
    assert choose_det_num_workers(1000, 148, 1000, workspace_budget_bytes=100) == 1


@dataclass(frozen=True)
class _GatherParams:
    src: cute.Tensor
    indices: cute.Tensor
    dst: cute.Tensor
    num_src: Int32


class _CpAsyncGatherProbe(WarpSpecialized):
    def __init__(self, rows: int, cols: int, pad_elems: int = 0):
        self.rows, self.cols, self.pad_elems = rows, cols, pad_elems
        self.swizzle_bytes = gather_swizzle_bytes(cutlass.BFloat16, cols)
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))
        self.smem_plan = SmemPlan()
        if pad_elems > 0:
            # 256-byte prefix forces tile base % 1024 != 0 (128B-aligned, not 1024B-aligned).
            self.smem_plan.buffer("pad", cutlass.BFloat16, align=1024)
        self.smem_plan.buffer("tile", cutlass.BFloat16, align=128 if pad_elems > 0 else 1024)

    @role(range(4))
    @cute.jit
    def copy_tile(self, params: _GatherParams, local: Local, work: WorkCursor):
        s_tile = self.buffer("tile")
        cols_16b = self.cols // 8
        src_base, row_bytes = Int64(params.src.iterator.toint()), Int64(self.cols * 2)
        while work.valid:
            idx = local.tid
            while idx < self.rows * cols_16b:
                r, c16 = idx // cols_16b, idx % cols_16b
                src_row = params.indices[r]
                valid = (src_row >= 0) and (src_row < params.num_src)
                cp_async_16b(
                    swizzled_smem_addr(s_tile, r, c16 * 8, 0, swizzle_bytes=self.swizzle_bytes),
                    src_base + Int64(cutlass.select_(valid, src_row, Int32(0))) * row_bytes + Int64(c16 * 16),
                    valid,
                )
                idx = idx + 128
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            e = local.tid
            while e < self.rows * self.cols:
                r, c = e // self.cols, e % self.cols
                params.dst[r, c] = s_tile[r, c, 0]
                e = e + 128
            work.advance()
        return work

    @cute.jit
    def __call__(self, src: cute.Tensor, indices: cute.Tensor, dst: cute.Tensor, num_src: Int32, stream: cuda.CUstream):
        bound = self.work.bind((1, 1, 1), None, None)
        self._launch(_GatherParams(src, indices, dst, num_src), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def _launch(self, params: _GatherParams, bound):
        layouts = {"tile": make_gather_smem_layout(cutlass.BFloat16, self.rows, self.cols, 1)}
        if cutlass.const_expr(self.pad_elems > 0):
            layouts["pad"] = cute.make_layout((self.pad_elems,))
        self.begin_roles(work=bound, layouts=layouts)
        self.run_roles(params)


@jit_cache
def _compile_gather_probe(rows: int, cols: int, pad_elems: int, checked: bool):
    op = _CpAsyncGatherProbe(rows, cols, pad_elems=pad_elems, checked=checked)
    return compile_tvm_ffi(
        op,
        _ft(cutlass.BFloat16, (cute.sym_int(), cols), 16),
        _ft(cutlass.Int32, (rows,)),
        _ft(cutlass.BFloat16, (rows, cols), 16),
        Int32(1),
        name="cp_async_gather_probe",
    )


@_REQUIRES_SM100
@pytest.mark.parametrize(
    "cols,pad_elems,checked",
    [(16, 0, True), (32, 0, True), (64, 0, True), (64, 128, True), (128, 0, True), (256, 0, True), (512, 0, False)],
)
def test_cp_async_gather_swizzle_and_zero_fill(cols, pad_elems, checked):
    rows, num_src = 32, 20
    src = torch.randn((num_src, cols), dtype=torch.bfloat16, device="cuda")
    indices = torch.tensor(
        [i % num_src if i % 5 != 0 else (-1 if i % 2 == 0 else num_src + 3) for i in range(rows)],
        dtype=torch.int32,
        device="cuda",
    )
    dst = torch.full((rows, cols), 7.0, dtype=torch.bfloat16, device="cuda")
    _compile_gather_probe(rows, cols, pad_elems, checked)(src, indices, dst, num_src)
    expected = torch.zeros_like(dst)
    valid = (indices >= 0) & (indices < num_src)
    expected[valid] = src[indices[valid].long()]
    torch.testing.assert_close(dst, expected, atol=0, rtol=0)


@dataclass(frozen=True)
class _DupAndMemParams:
    idx1: cute.Tensor
    idx2: cute.Tensor
    chain_out: cute.Tensor
    has_dup1: cute.Tensor
    has_dup2: cute.Tensor
    buf: cute.Tensor
    delta_out: cute.Tensor
    scatter_out: cute.Tensor
    seqlen_k_limit: Int32


class _DupChainAndGlobalMemProbe(WarpSpecialized):
    """Runs build_smem_dup_chain back-to-back in a subset role while role(4) exercises global f32x4 ops."""

    def __init__(self, tile_k: int, use_limit: bool = False):
        self.tile_k, self.use_limit = tile_k, use_limit
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))
        self.dup_bar = NamedBarrier(128)
        self.smem_plan = SmemPlan()
        for name in ("s_idx", "s_chain", "s_has_dup"):
            self.smem_plan.buffer(name, cutlass.Int32, align=16)

    @role(range(4))
    @cute.jit
    def dup_worker(self, params: _DupAndMemParams, local: Local, work: WorkCursor):
        s_idx, s_chain, s_has_dup = self.buffer("s_idx"), self.buffer("s_chain"), self.buffer("s_has_dup")
        limit = params.seqlen_k_limit if cutlass.const_expr(self.use_limit) else None
        while work.valid:
            r = local.tid
            while r < self.tile_k:
                s_idx[r] = params.idx1[r]
                r = r + 128
            self.dup_bar.sync(aligned=True)
            h1 = build_smem_dup_chain(s_idx, s_chain, s_has_dup, self.tile_k, local.tid, self.dup_bar, limit)
            # Re-run immediately without an extra barrier to expose WAR races on s_has_dup.
            r = local.tid
            while r < self.tile_k:
                s_idx[r] = params.idx2[r]
                r = r + 128
            self.dup_bar.sync(aligned=True)
            h2 = build_smem_dup_chain(s_idx, s_chain, s_has_dup, self.tile_k, local.tid, self.dup_bar, limit)
            r = local.tid
            while r < self.tile_k:
                params.chain_out[r] = s_chain[r]
                r = r + 128
            params.has_dup1[local.tid], params.has_dup2[local.tid] = h1, h2
            work.advance()
        return work

    @role(4)
    @cute.jit
    def mem_bystander(self, params: _DupAndMemParams, local: Local, work: WorkCursor):
        while work.valid:
            ptr = Int64(params.buf.iterator.toint()) + Int64(local.lane) * Int64(16)
            x0, x1, x2, x3 = ld_global_f32x4(ptr)
            st_global_f32x4(ptr, x0 + Float32(3.0), x1 + Float32(3.0), x2 + Float32(3.0), x3 + Float32(3.0))
            y0, _, _, _ = ld_global_f32x4(ptr)
            params.delta_out[local.lane] = y0 - x0
            if local.lane == 0:
                red_global_add_f32x4(
                    Int64(params.scatter_out.iterator.toint()), Float32(1.5), Float32(2.5), Float32(3.5), Float32(4.5)
                )
                cute.arch.fence_acq_rel_cta()
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        idx1: cute.Tensor,
        idx2: cute.Tensor,
        chain_out: cute.Tensor,
        has_dup1: cute.Tensor,
        has_dup2: cute.Tensor,
        buf: cute.Tensor,
        delta_out: cute.Tensor,
        scatter_out: cute.Tensor,
        seqlen_k_limit: Int32,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((1, 1, 1), None, None)
        params = _DupAndMemParams(
            idx1, idx2, chain_out, has_dup1, has_dup2, buf, delta_out, scatter_out, seqlen_k_limit
        )
        self._launch(params, bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def _launch(self, params: _DupAndMemParams, bound):
        self.begin_roles(
            work=bound,
            layouts={
                "s_idx": cute.make_layout((self.tile_k,)),
                "s_chain": cute.make_layout((self.tile_k,)),
                "s_has_dup": cute.make_layout((4,)),
            },
        )
        self.run_roles(params)


@jit_cache
def _compile_dup_and_mem_probe(tile_k: int, use_limit: bool):
    op = _DupChainAndGlobalMemProbe(tile_k, use_limit=use_limit, checked=True)
    return compile_tvm_ffi(
        op,
        _ft(cutlass.Int32, (tile_k,)),
        _ft(cutlass.Int32, (tile_k,)),
        _ft(cutlass.Int32, (tile_k,)),
        _ft(cutlass.Int32, (128,)),
        _ft(cutlass.Int32, (128,)),
        _ft(cutlass.Float32, (128,), 16),
        _ft(cutlass.Float32, (32,)),
        _ft(cutlass.Float32, (4,), 16),
        Int32(1),
        name="dup_chain_and_mem_probe",
    )


def _reference_dup_chain(indices: list[int], limit: int | None = None) -> tuple[list[int], int]:
    tile_k, chain, has_dup = len(indices), [], 0
    for r, kv in enumerate(indices):
        if kv < 0 or (limit is not None and kv >= limit):
            chain.append(r | (tile_k << DUP_NEXT_SHIFT))
            continue
        owner = next(j for j in range(r + 1) if indices[j] == kv)
        nxt = next((j for j in range(r + 1, tile_k) if indices[j] == kv), tile_k)
        has_dup |= int(owner != r)
        chain.append(owner | (nxt << DUP_NEXT_SHIFT))
    return chain, has_dup


@_REQUIRES_SM100
@pytest.mark.parametrize("limit", [None, 8])
@pytest.mark.parametrize(
    "indices_list",
    [list(range(64)), [5] * 64, [-1] * 64, [3, -1, 7, 3, 9, -1, 7, 3] * 8, [10] * 64],
)
def test_dup_chain_reuse_and_global_f32x4_ops(indices_list, limit):
    tile_k = len(indices_list)
    idx1 = torch.zeros((tile_k,), dtype=torch.int32, device="cuda")
    idx2 = torch.tensor(indices_list, dtype=torch.int32, device="cuda")
    chain_out = torch.empty_like(idx2)
    h1, h2 = (torch.full((128,), -1, dtype=torch.int32, device="cuda") for _ in range(2))
    fn = _compile_dup_and_mem_probe(tile_k, limit is not None)
    exp_chain, exp_has_dup = _reference_dup_chain(indices_list, limit=limit)
    for _ in range(8 if indices_list == list(range(64)) and limit is None else 1):
        buf = torch.ones((128,), dtype=torch.float32, device="cuda")
        delta = torch.zeros((32,), dtype=torch.float32, device="cuda")
        scatter = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32, device="cuda")
        fn(idx1, idx2, chain_out, h1, h2, buf, delta, scatter, limit or 0)
        assert chain_out.cpu().tolist() == exp_chain and torch.all(h1 == 1) and torch.all(h2 == exp_has_dup)
        torch.testing.assert_close(delta.cpu(), torch.full((32,), 3.0))
        torch.testing.assert_close(buf.cpu(), torch.full((128,), 4.0))
        torch.testing.assert_close(scatter.cpu(), torch.tensor([11.5, 22.5, 33.5, 44.5]), atol=0, rtol=0)


@_REQUIRES_SM100
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "num_workers,num_elems,accumulate,checked",
    [(1, 16, False, True), (7, 512, True, True), (5, 13, False, True), (9, 515, True, True), (16, 1024, False, False)],
)
def test_reduce_deterministic_accum_bitwise_oracle(out_dtype, num_workers, num_elems, accumulate, checked):
    gen = torch.Generator(device="cuda").manual_seed(42)
    accum = torch.randn((num_workers, num_elems), dtype=torch.float32, device="cuda", generator=gen)
    init = torch.randn((num_elems,), dtype=out_dtype, device="cuda", generator=gen)
    out = init.clone() if accumulate else torch.empty((num_elems,), dtype=out_dtype, device="cuda")
    reduce_deterministic_accum(accum, out, accumulate=accumulate, checked=checked)
    ref = init.to(torch.float32) if accumulate else torch.zeros((num_elems,), dtype=torch.float32, device="cuda")
    for w in range(num_workers):
        ref = ref + accum[w]
    assert torch.equal(out, ref.to(out_dtype))


@_REQUIRES_SM100
def test_reduce_deterministic_accum_cache_and_validation():
    compile_deterministic_reduce.cache_clear()
    for num_workers, num_elems in [(1, 1), (4, 16), (7, 515), (9, 1024)]:
        reduce_deterministic_accum(
            torch.ones((num_workers, num_elems), dtype=torch.float32, device="cuda"),
            torch.empty((num_elems,), dtype=torch.float32, device="cuda"),
        )
    info = compile_deterministic_reduce.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 4

    a = torch.arange(258, device="cuda", dtype=torch.float32).view(2, 129)
    with pytest.raises(ValueError, match="overlap"):
        reduce_deterministic_accum(a, a.flatten()[128:257])
    with pytest.raises(ValueError, match="must match out.shape"):
        reduce_deterministic_accum(
            torch.zeros((2, 8), device="cuda", dtype=torch.float32),
            torch.zeros((4,), device="cuda", dtype=torch.float32),
        )


@dataclass(frozen=True)
class _FindSeqParams:
    cu_seqlens: cute.Tensor
    num_seqs: Int32
    seq_out: cute.Tensor
    start_out: cute.Tensor
    end_out: cute.Tensor


class _FindSeqProbe(WarpSpecialized):
    def __init__(self):
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @role(0)
    @cute.jit
    def run(self, params: _FindSeqParams, local: Local, work: WorkCursor):
        while work.valid:
            tok, _, _ = work.item
            seq, s, e = find_sequence_warp(params.cu_seqlens, params.num_seqs, tok, local.lane)
            if local.lane == 0:
                params.seq_out[tok], params.start_out[tok], params.end_out[tok] = seq, s, e
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Tensor,
        num_seqs: Int32,
        total_tokens: Int32,
        seq_out: cute.Tensor,
        start_out: cute.Tensor,
        end_out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((total_tokens, 1, 1), None, None)
        self._launch(_FindSeqParams(cu_seqlens, num_seqs, seq_out, start_out, end_out), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def _launch(self, params: _FindSeqParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def _compile_find_seq():
    t = cute.sym_int()
    return compile_tvm_ffi(
        _FindSeqProbe(checked=True),
        make_fake_strided_tensor(cutlass.Int32, (cute.sym_int64(),), contiguous_dim=None),
        Int32(1),
        Int32(1),
        _ft(cutlass.Int32, (t,)),
        _ft(cutlass.Int32, (t,)),
        _ft(cutlass.Int32, (t,)),
        name="find_seq_probe",
    )


@_REQUIRES_SM100
def test_find_sequence_warp_multilevel_empty_and_int32_max():
    lengths = [0 if i % 7 == 0 else (i % 5 + 1) for i in range(45)]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    probe_n = cu[-1] + 2
    seq_out, start_out, end_out = (torch.empty((probe_n,), dtype=torch.int32, device="cuda") for _ in range(3))
    fn = _compile_find_seq()
    fn(torch.tensor(cu, dtype=torch.int32, device="cuda"), len(lengths), probe_n, seq_out, start_out, end_out)

    exp_seq = [next((s for s in range(len(lengths)) if cu[s + 1] > tok), len(lengths)) for tok in range(probe_n)]
    assert seq_out.cpu().tolist() == exp_seq
    assert start_out.cpu().tolist() == [cu[s] for s in exp_seq]
    assert end_out.cpu().tolist() == [cu[s + 1] if s < len(lengths) else cu[-1] for s in exp_seq]

    num_seqs = 2**31 - 2
    cu_virt = torch.zeros((1,), dtype=torch.int32, device="cuda").as_strided((num_seqs + 1,), (0,))
    s1, st1, e1 = (torch.empty((1,), dtype=torch.int32, device="cuda") for _ in range(3))
    fn(cu_virt, num_seqs, 1, s1, st1, e1)
    assert (int(s1.item()), int(st1.item()), int(e1.item())) == (num_seqs, 0, 0)
