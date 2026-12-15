"""Native warpdrive preprocess (dPsum + lse_log2 / scale_p) and deterministic dSink kernels."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, const_expr, cute

from attn_gym._backends.cute.utils import initialized_cuda_device
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import (
    LOG2_E,
    sparse_mla_qhead_tile,
    warp_reduce,
)
from attn_gym.warpdrive import (
    Local,
    OneShot,
    Raster,
    SingleCta,
    SmemPlan,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

_TORCH_TO_CUTLASS = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}


@dataclass(frozen=True)
class _PreprocessParams:
    mO: cute.Tensor
    mdO: cute.Tensor
    mOlo: cute.Tensor | None
    mLse: cute.Tensor
    mDpsum: cute.Tensor
    mLseLog2: cute.Tensor | None
    mRowMax: cute.Tensor | None
    mScaleP: cute.Tensor | None
    mLiveCuQ: cute.Tensor | None
    softmax_scale: Float32


class SparseMlaBwdPreprocessKernel(WarpSpecialized):
    """Fused ``dPsum = sum(O * dO)`` and ``lse_log2`` / ``scale_p`` preprocess with tile-width padding.

    Each warp processes one ``(token, head)`` row:
    - Real heads ``h < nheads``: 128-bit vectorized dot product over ``head_dim_v`` (adding ``o_lo``
      when provided), plus ``lse_log2`` (recompute-P) or per-group ``scale_p`` (load-P).
    - Padded heads ``nheads <= h < qhead_tile``: zero-fills ``dpsum`` / ``scale_p`` and writes
      ``+inf`` to ``lse_log2`` so TMA-padded Q rows produce ``P = 0`` without separate fill launches.
    """

    cluster = SingleCta()
    _WARPS_PER_CTA = 4

    def __init__(
        self,
        nheads: int,
        head_dim_v: int = 512,
        recompute_p: bool = True,
        has_o_lo: bool = False,
        has_live_cu_q: bool = False,
    ):
        assert head_dim_v % 32 == 0
        self.nheads = nheads
        self.qhead_tile = sparse_mla_qhead_tile(nheads)
        self.head_dim_v = head_dim_v
        self.recompute_p = recompute_p
        self.has_o_lo = has_o_lo
        self.has_live_cu_q = has_live_cu_q
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,  # (total_tokens, nheads, head_dim_v)
        mdO: cute.Tensor,  # (total_tokens, nheads, head_dim_v)
        mOlo: cute.Tensor | None,  # (total_tokens, nheads, head_dim_v) or None
        mLse: cute.Tensor,  # (total_tokens, nheads)
        mDpsum: cute.Tensor,  # (total_tokens, qhead_tile)
        mLseLog2: cute.Tensor | None,  # (total_tokens, qhead_tile) or None
        mRowMax: cute.Tensor | None,  # (total_tokens, num_groups, nheads) or None
        mScaleP: cute.Tensor | None,  # (total_tokens, num_groups, qhead_tile) or None
        mLiveCuQ: cute.Tensor | None,  # (live_num_seqs + 1,) or None
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        total_tokens = mO.shape[0]
        num_ctas = total_tokens * (self.qhead_tile // self._WARPS_PER_CTA)
        bound = self.work.bind((num_ctas, 1, 1))
        self.kernel(
            mO,
            mdO,
            mOlo,
            mLse,
            mDpsum,
            mLseLog2,
            mRowMax,
            mScaleP,
            mLiveCuQ,
            softmax_scale,
            bound,
        ).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mOlo: cute.Tensor | None,
        mLse: cute.Tensor,
        mDpsum: cute.Tensor,
        mLseLog2: cute.Tensor | None,
        mRowMax: cute.Tensor | None,
        mScaleP: cute.Tensor | None,
        mLiveCuQ: cute.Tensor | None,
        softmax_scale: Float32,
        bound,
    ):
        self.begin_roles(work=bound)
        params = _PreprocessParams(
            mO=mO,
            mdO=mdO,
            mOlo=mOlo,
            mLse=mLse,
            mDpsum=mDpsum,
            mLseLog2=mLseLog2,
            mRowMax=mRowMax,
            mScaleP=mScaleP,
            mLiveCuQ=mLiveCuQ,
            softmax_scale=softmax_scale,
        )
        self.run_roles(params)

    @role(range(4))
    @cute.jit
    def compute(self, params: _PreprocessParams, *, work: WorkCursor, me: Local):
        warp_idx = me.warp
        lane_idx = me.lane
        vec_elems = 128 // params.mO.element_type.width  # 8 for bf16/fp16
        iters = self.head_dim_v // (cute.arch.WARP_SIZE * vec_elems)
        assert iters * cute.arch.WARP_SIZE * vec_elems == self.head_dim_v
        live_end = (
            Int32(params.mLiveCuQ[params.mLiveCuQ.shape[0] - Int32(1)])
            if const_expr(self.has_live_cu_q)
            else params.mO.shape[0]
        )

        while work.valid:
            cta_idx, _, _ = work.item
            row_idx = cta_idx * Int32(self._WARPS_PER_CTA) + warp_idx
            tok = row_idx // Int32(self.qhead_tile)
            h = row_idx % Int32(self.qhead_tile)

            if (tok < live_end) & (h < Int32(self.nheads)):
                acc = Float32(0.0)
                o_row = cute.tiled_divide(params.mO[tok, h, None], (vec_elems,))
                do_row = cute.tiled_divide(params.mdO[tok, h, None], (vec_elems,))
                if const_expr(self.has_o_lo):
                    olo_row = cute.tiled_divide(params.mOlo[tok, h, None], (vec_elems,))
                for it in cutlass.range_constexpr(iters):
                    blk = Int32(it * cute.arch.WARP_SIZE) + lane_idx
                    r_o = cute.make_rmem_tensor((vec_elems,), params.mO.element_type)
                    r_do = cute.make_rmem_tensor((vec_elems,), params.mdO.element_type)
                    cute.autovec_copy(o_row[None, blk], r_o)
                    cute.autovec_copy(do_row[None, blk], r_do)
                    o_f32 = r_o.load().to(Float32)
                    if const_expr(self.has_o_lo):
                        r_olo = cute.make_rmem_tensor((vec_elems,), params.mOlo.element_type)
                        cute.autovec_copy(olo_row[None, blk], r_olo)
                        o_f32 = o_f32 + r_olo.load().to(Float32)
                    prod = o_f32 * r_do.load().to(Float32)
                    r_prod = cute.make_rmem_tensor((vec_elems,), Float32)
                    r_prod.store(prod)
                    for e in cutlass.range_constexpr(vec_elems):
                        acc = acc + r_prod[e]

                acc = warp_reduce(acc, operator.add)
                lse_val = Float32(params.mLse[tok, h])
                lse_nat = lse_val if lse_val != -Float32.inf else Float32(0.0)

                if lane_idx == Int32(0):
                    params.mDpsum[tok, h] = acc
                    if const_expr(self.recompute_p):
                        params.mLseLog2[tok, h] = lse_nat

                if const_expr(not self.recompute_p):
                    num_groups = params.mRowMax.shape[1]
                    g = lane_idx
                    while g < num_groups:
                        rm = Float32(params.mRowMax[tok, g, h])
                        sc = Float32(0.0)
                        if (rm != -Float32.inf) & (lse_val != -Float32.inf) & (lse_val != Float32.inf):
                            exp_arg = (params.softmax_scale * rm - lse_val) * Float32(LOG2_E)
                            sc = cute.math.exp2(cutlass.min(exp_arg, Float32(0.0)), fastmath=True)
                        params.mScaleP[tok, g, h] = sc
                        g = g + Int32(cute.arch.WARP_SIZE)
            else:
                if lane_idx == Int32(0):
                    params.mDpsum[tok, h] = Float32(0.0)
                    if const_expr(self.recompute_p):
                        params.mLseLog2[tok, h] = Float32.inf
                if const_expr(not self.recompute_p):
                    num_groups = params.mScaleP.shape[1]
                    g = lane_idx
                    while g < num_groups:
                        params.mScaleP[tok, g, h] = Float32(0.0)
                        g = g + Int32(cute.arch.WARP_SIZE)

            work.advance()
        return work


@jit_cache
def _compile_preprocess(
    dtype_cute: type,
    nheads: int,
    head_dim_v: int,
    recompute_p: bool,
    has_o_lo: bool,
    has_live_cu_q: bool = False,
    checked: bool = False,
):
    sym = cute.sym_int
    total_tokens = sym()
    num_groups = sym()
    live_cu_len = sym()
    div = 128 // dtype_cute.width
    qhead_tile = sparse_mla_qhead_tile(nheads)

    def _ft(dt, shape, div_v=1):
        return cute.runtime.make_fake_compact_tensor(
            dt, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=div_v * (dt.width // 8)
        )

    mO = _ft(dtype_cute, (total_tokens, nheads, head_dim_v), div)
    mdO = _ft(dtype_cute, (total_tokens, nheads, head_dim_v), div)
    mOlo = _ft(dtype_cute, (total_tokens, nheads, head_dim_v), div) if has_o_lo else None
    mLse = _ft(Float32, (total_tokens, nheads), 1)
    mDpsum = _ft(Float32, (total_tokens, qhead_tile), 1)
    mLseLog2 = _ft(Float32, (total_tokens, qhead_tile), 1) if recompute_p else None
    mRowMax = _ft(Float32, (total_tokens, num_groups, nheads), 1) if not recompute_p else None
    mScaleP = _ft(Float32, (total_tokens, num_groups, qhead_tile), 1) if not recompute_p else None
    mLiveCuQ = _ft(Int32, (live_cu_len,), 1) if has_live_cu_q else None

    op = SparseMlaBwdPreprocessKernel(
        nheads=nheads,
        head_dim_v=head_dim_v,
        recompute_p=recompute_p,
        has_o_lo=has_o_lo,
        has_live_cu_q=has_live_cu_q,
        checked=checked,
    )
    return compile_tvm_ffi(
        op,
        mO,
        mdO,
        mOlo,
        mLse,
        mDpsum,
        mLseLog2,
        mRowMax,
        mScaleP,
        mLiveCuQ,
        Float32(1.0),
        name="sparse_mla_bwd_preprocess",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


def run_bwd_preprocess(
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    *,
    recompute_p: bool,
    row_max: torch.Tensor | None = None,
    o_lo: torch.Tensor | None = None,
    live_cu_seqlens_q: torch.Tensor | None = None,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute tile-padded ``(dpsum, lse_log2, scale_p)`` in one fused warpdrive launch."""
    if out.dtype not in _TORCH_TO_CUTLASS:
        raise ValueError(f"run_bwd_preprocess: unsupported dtype {out.dtype}")
    if o_lo is not None and o_lo.dtype != out.dtype:
        raise ValueError(f"run_bwd_preprocess: o_lo.dtype ({o_lo.dtype}) must match out.dtype ({out.dtype})")
    nheads = out.shape[-2]
    head_dim_v = out.shape[-1]
    qhead_tile = sparse_mla_qhead_tile(nheads)
    lead_shape = out.shape[:-2]
    total_tokens = 1
    for d in lead_shape:
        total_tokens *= d

    out_2d = out.contiguous().reshape(total_tokens, nheads, head_dim_v)
    dout_2d = dout.contiguous().reshape(total_tokens, nheads, head_dim_v)
    olo_2d = o_lo.contiguous().reshape(total_tokens, nheads, head_dim_v) if o_lo is not None else None
    lse_2d = lse.contiguous().reshape(total_tokens, nheads)

    dpsum = torch.empty(*lead_shape, qhead_tile, dtype=torch.float32, device=out.device)
    dpsum_2d = dpsum.reshape(total_tokens, qhead_tile)

    if recompute_p:
        lse_log2 = torch.empty(*lead_shape, qhead_tile, dtype=torch.float32, device=out.device)
        lse_log2_2d = lse_log2.reshape(total_tokens, qhead_tile)
        row_max_3d = None
        scale_p = None
        scale_p_3d = None
    else:
        assert row_max is not None
        num_groups = row_max.shape[-2]
        lse_log2 = None
        lse_log2_2d = None
        row_max_3d = row_max.contiguous().reshape(total_tokens, num_groups, nheads)
        scale_p = torch.empty(*lead_shape, num_groups, qhead_tile, dtype=torch.float32, device=out.device)
        scale_p_3d = scale_p.reshape(total_tokens, num_groups, qhead_tile)

    live_cu_q = None if live_cu_seqlens_q is None else live_cu_seqlens_q.contiguous().to(torch.int32)
    with compile_target_scope(detect_compile_target(out.device.index)):
        compiled = _compile_preprocess(
            _TORCH_TO_CUTLASS[out.dtype],
            nheads,
            head_dim_v,
            recompute_p,
            o_lo is not None,
            has_live_cu_q=live_cu_q is not None,
            checked=checked,
        )
    with initialized_cuda_device(out):
        compiled(
            out_2d,
            dout_2d,
            olo_2d,
            lse_2d,
            dpsum_2d,
            lse_log2_2d,
            row_max_3d,
            scale_p_3d,
            live_cu_q,
            float(softmax_scale),
        )
    return dpsum, lse_log2, scale_p


# --------------------------------------------------------------------------- #
# Deterministic dSink reduction                                               #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _DsinkParams:
    mDpsum: cute.Tensor
    mLse: cute.Tensor
    mSink: cute.Tensor
    mDSink: cute.Tensor
    mLiveCuQ: cute.Tensor | None
    sReduce: cute.Tensor


class SparseMlaBwdDsinkReduceKernel(WarpSpecialized):
    """Bitwise-deterministic per-head reduction ``dsink[h] = -sum_t(dpsum[t, h] * exp(sink[h] - lse[t, h]))``."""

    cluster = SingleCta()
    _NUM_WARPS = 8

    def __init__(self, has_live_cu_q: bool = False):
        self.has_live_cu_q = has_live_cu_q
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("reduce", Float32, align=16)
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @cute.jit
    def __call__(
        self,
        mDpsum: cute.Tensor,  # (rows, nheads)
        mLse: cute.Tensor,  # (rows, nheads)
        mSink: cute.Tensor,  # (nheads,)
        mDSink: cute.Tensor,  # (nheads,)
        mLiveCuQ: cute.Tensor | None,  # (live_num_seqs + 1,) or None
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((mSink.shape[0], 1, 1))
        self.kernel(mDpsum, mLse, mSink, mDSink, mLiveCuQ, bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mDpsum: cute.Tensor,
        mLse: cute.Tensor,
        mSink: cute.Tensor,
        mDSink: cute.Tensor,
        mLiveCuQ: cute.Tensor | None,
        bound,
    ):
        self.begin_roles(work=bound, layouts={"reduce": cute.make_layout((self._NUM_WARPS,))})
        params = _DsinkParams(
            mDpsum=mDpsum,
            mLse=mLse,
            mSink=mSink,
            mDSink=mDSink,
            mLiveCuQ=mLiveCuQ,
            sReduce=self.buffer("reduce"),
        )
        self.run_roles(params)

    @role(range(8))
    @cute.jit
    def reduce(self, params: _DsinkParams, *, work: WorkCursor, me: Local):
        tidx = me.tid
        lane_idx = me.lane
        warp_idx = me.warp
        num_threads = self._NUM_WARPS * cute.arch.WARP_SIZE
        live_rows = (
            Int32(params.mLiveCuQ[params.mLiveCuQ.shape[0] - Int32(1)])
            if const_expr(self.has_live_cu_q)
            else params.mDpsum.shape[0]
        )

        while work.valid:
            head_idx, _, _ = work.item
            sink_val = Float32(params.mSink[head_idx])
            acc = Float32(0.0)
            row = tidx
            while row < live_rows:
                lse_val = Float32(params.mLse[row, head_idx])
                dpsum_val = Float32(params.mDpsum[row, head_idx])
                sink_prob = Float32(0.0)
                if lse_val == -Float32.inf:
                    sink_prob = Float32(1.0)
                elif lse_val != Float32.inf:
                    sink_prob = cute.math.exp2(
                        cutlass.min((sink_val - lse_val) * Float32(LOG2_E), Float32(0.0)), fastmath=True
                    )
                acc = acc - sink_prob * dpsum_val
                row = row + Int32(num_threads)

            acc = warp_reduce(acc, operator.add)
            if lane_idx == Int32(0):
                params.sReduce[warp_idx] = acc
            cute.arch.sync_threads()

            if warp_idx == Int32(0):
                w_val = params.sReduce[lane_idx] if lane_idx < Int32(self._NUM_WARPS) else Float32(0.0)
                total = warp_reduce(w_val, operator.add)
                if lane_idx == Int32(0):
                    params.mDSink[head_idx] = total.to(params.mDSink.element_type)
            cute.arch.sync_threads()
            work.advance()
        return work


@jit_cache
def _compile_dsink_reduce(sink_dtype_cute: type, has_live_cu_q: bool = False, checked: bool = False):
    sym = cute.sym_int
    rows = sym()
    nheads = sym()
    dpsum_stride0 = sym()
    live_cu_len = sym()

    mDpsum = cute.runtime.make_fake_tensor(Float32, (rows, nheads), stride=(dpsum_stride0, 1), assumed_align=4)
    mLse = cute.runtime.make_fake_compact_tensor(Float32, (rows, nheads), stride_order=(1, 0), assumed_align=4)
    mSink = cute.runtime.make_fake_compact_tensor(
        sink_dtype_cute, (nheads,), stride_order=(0,), assumed_align=sink_dtype_cute.width // 8
    )
    mDSink = cute.runtime.make_fake_compact_tensor(
        sink_dtype_cute, (nheads,), stride_order=(0,), assumed_align=sink_dtype_cute.width // 8
    )
    mLiveCuQ = (
        cute.runtime.make_fake_compact_tensor(Int32, (live_cu_len,), stride_order=(0,), assumed_align=4)
        if has_live_cu_q
        else None
    )
    op = SparseMlaBwdDsinkReduceKernel(has_live_cu_q=has_live_cu_q, checked=checked)
    return compile_tvm_ffi(
        op,
        mDpsum,
        mLse,
        mSink,
        mDSink,
        mLiveCuQ,
        name="sparse_mla_bwd_dsink_reduce",
        opt_level=2,
        gpu_arch=get_compile_target().gpu_arch,
    )


def run_bwd_dsink_reduce(
    dpsum_valid: torch.Tensor,
    lse: torch.Tensor,
    attention_sink: torch.Tensor,
    *,
    live_cu_seqlens_q: torch.Tensor | None = None,
    checked: bool = False,
) -> torch.Tensor:
    """Compute ``dsink`` (same dtype/shape as ``attention_sink``) deterministically."""
    nheads = attention_sink.shape[0]
    rows = lse.numel() // nheads
    dpsum_2d = dpsum_valid.reshape(rows, nheads)
    lse_2d = lse.contiguous().reshape(rows, nheads)
    sink_1d = attention_sink.contiguous()
    live_cu_q = None if live_cu_seqlens_q is None else live_cu_seqlens_q.contiguous().to(torch.int32)
    dsink = torch.empty_like(sink_1d)
    with compile_target_scope(detect_compile_target(lse.device.index)):
        compiled = _compile_dsink_reduce(
            _TORCH_TO_CUTLASS[sink_1d.dtype], has_live_cu_q=live_cu_q is not None, checked=checked
        )
    with initialized_cuda_device(lse):
        compiled(dpsum_2d, lse_2d, sink_1d, dsink, live_cu_q)
    return dsink
