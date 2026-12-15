"""Row-dot and sink-gradient preprocessing for general gather attention backward."""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, cute

from attn_gym.sparse._warpdrive_common import LOG2_E
from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache, make_fake_strided_tensor


@dataclass(frozen=True)
class _Rows:
    out: cute.Tensor
    dout: cute.Tensor
    lse: cute.Tensor
    delta: cute.Tensor
    sink: cute.Tensor | None
    dsink: cute.Tensor | None
    cuq: cute.Tensor


class SparseBwdPreprocessKernel(WarpSpecialized):
    """One warp per (batch, head, query) computes delta and optional per-row dSink in FP32."""

    def __init__(self, width: int):
        self.width = width
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    @role(range(4))
    @cute.jit
    def preprocess(self, p: _Rows, work: WorkCursor, me: Local):
        valid_tokens = p.out.shape[2]
        if p.cuq.shape[0] > 1:
            valid_tokens = cutlass.min(valid_tokens, p.cuq[p.cuq.shape[0] - 1])
        t_tiles = cute.ceil_div(p.out.shape[2], 4)
        num_heads = p.out.shape[1]
        while work.valid:
            linear = work.item[0]
            tile = linear % t_tiles
            rem = linear // t_tiles
            h = rem % num_heads
            b = rem // num_heads
            t = tile * 4 + me.warp
            if t < valid_tokens:
                total = Float32(0)
                for i in cutlass.range_constexpr((self.width + 31) // 32):
                    d = me.lane + i * 32
                    if d < self.width:
                        total += Float32(p.out[b, h, t, d]) * Float32(p.dout[b, h, t, d])
                total = cute.arch.warp_reduction_sum(total)
                if me.lane == 0:
                    p.delta[b, h, t] = total
                    if cutlass.const_expr(p.sink is not None):
                        lse = p.lse[b, h, t]
                        sink = Float32(p.sink[h])
                        dsink = Float32(0)
                        if lse > -Float32.inf and lse < Float32.inf:
                            dsink = -total * cute.math.exp2(
                                cutlass.min((sink - lse) * LOG2_E, Float32(0.0)), fastmath=True
                            )
                        p.dsink[b, h, t] = dsink
            elif t < p.out.shape[2] and me.lane == 0:
                # Capacity beyond the last packed document can contain arbitrary forward/dO bits.
                p.delta[b, h, t] = Float32(0)
                if cutlass.const_expr(p.dsink is not None):
                    p.dsink[b, h, t] = Float32(0)
            work.advance()
        return work

    @cute.jit
    def __call__(self, out, dout, lse, delta, sink, dsink, cuq, stream: cuda.CUstream):
        b, h, t, _ = out.shape
        bound = self.work.bind((cute.ceil_div(t, 4) * h * b, 1, 1))
        self.kernel.set_name_prefix("wd_sparse_bwd_preprocess")
        self.kernel(_Rows(out, dout, lse, delta, sink, dsink, cuq), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def kernel(self, p: _Rows, bound):
        self.begin_roles(work=bound)
        self.run_roles(p, entry_sync=False)


@jit_cache
def compile_sparse_bwd_preprocess(width: int, sink_dtype: type | None, checked: bool = False):
    b, h, t = (cute.sym_int() for _ in range(3))

    def x():
        return make_fake_strided_tensor(cutlass.BFloat16, (b, h, t, width), contiguous_dim=None)

    def row():
        return make_fake_strided_tensor(Float32, (b, h, t), contiguous_dim=None)

    sink = make_fake_strided_tensor(sink_dtype, (h,), contiguous_dim=None) if sink_dtype is not None else None
    op = SparseBwdPreprocessKernel.get_or_build(width, checked=checked)
    cuq = make_fake_strided_tensor(cutlass.Int32, (cute.sym_int(),))
    return compile_tvm_ffi(
        op,
        x(),
        x(),
        row(),
        row(),
        sink,
        row() if sink is not None else None,
        cuq,
        name="wd_sparse_bwd_preprocess",
        gpu_arch=get_compile_target().gpu_arch,
    )
