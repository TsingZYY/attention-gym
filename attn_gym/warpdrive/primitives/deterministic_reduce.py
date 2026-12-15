# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic per-worker FP32 private-slice reduction on warpdrive.

Backward kernels running under :class:`~attn_gym.warpdrive.FoldedPartition` write gradients into
per-worker private FP32 slices ``accum[worker, 0:num_elems]`` and finish with
:func:`reduce_deterministic_accum`, which sums ``worker = 0, 1, ..., num_workers - 1`` in fixed
ascending order with 128-bit vector loads and 64-bit slice addressing.
"""

from dataclasses import dataclass

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym.warpdrive import Local, OneShot, Raster, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target, get_compile_target
from attn_gym.warpdrive.primitives.gather_copy import ld_global_f32x4, st_global_f32x4

_TORCH_TO_CUTLASS = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}

_DEFAULT_WORKSPACE_BUDGET_BYTES = 256 * 1024 * 1024  # 256 MiB per gradient buffer


def get_num_sms(device: torch.device | int | None = None) -> int:
    """Return multiprocessor count for a CUDA device (safe fallback on CPU/fake devices)."""
    if device is None:
        if not torch.cuda.is_available():
            return 1
        device = torch.cuda.current_device()
    dev = torch.device(device)
    if dev.type != "cuda":
        return 1
    return int(torch.cuda.get_device_properties(dev).multi_processor_count)


def choose_det_num_workers(
    total_items: int,
    max_workers: int,
    slice_elems: int,
    *,
    workspace_budget_bytes: int = _DEFAULT_WORKSPACE_BUDGET_BYTES,
) -> int:
    """Choose deterministic worker count bounded by work items, SM count, and FP32 workspace.

    Guarantees at least 1 worker and never exceeds ``min(total_items, max_workers)`` when
    ``total_items > 0``.
    """
    if total_items <= 0 or max_workers <= 0:
        return 1
    slice_bytes = max(slice_elems * 4, 1)
    budget_workers = max(workspace_budget_bytes // slice_bytes, 1)
    return max(1, min(total_items, max_workers, budget_workers))


@dataclass(frozen=True)
class _ReduceParams:
    accum: cute.Tensor  # (num_workers * num_elems,) float32, contiguous
    out: cute.Tensor  # (num_elems,) out_dtype, contiguous
    num_workers: Int32
    num_elems: Int64


class DeterministicAccumReduceKernel(WarpSpecialized):
    """Single-role warpdrive kernel that sums ``accum[0..W-1, :]`` in fixed worker order."""

    THREADS = 128
    VEC = 4  # 128-bit FP32 vector load width
    ELEMS_PER_CTA = THREADS * VEC  # 512 elements per CTA

    def __init__(self, out_dtype: type, *, accumulate: bool = False):
        self.out_dtype = out_dtype
        self.accumulate = accumulate
        self.work = WorkStream(mapping=Raster(), schedule=OneShot(grid="1d"))

    @role(range(4))
    @cute.jit
    def reduce(self, params: _ReduceParams, local: Local, work: WorkCursor):
        while work.valid:
            cta_idx, _, _ = work.item
            base = Int64(cta_idx) * Int64(self.ELEMS_PER_CTA) + Int64(local.tid) * Int64(self.VEC)
            num_elems = params.num_elems
            num_workers = params.num_workers

            if (num_elems & Int64(3)) == Int64(0) and base + Int64(self.VEC) <= num_elems:
                elem_byte_off = base * Int64(4)
                if cutlass.const_expr(self.accumulate):
                    if cutlass.const_expr(self.out_dtype is cutlass.Float32):
                        acc0, acc1, acc2, acc3 = ld_global_f32x4(Int64(params.out.iterator.toint()) + elem_byte_off)
                    else:
                        acc0 = Float32(params.out[base + Int64(0)])
                        acc1 = Float32(params.out[base + Int64(1)])
                        acc2 = Float32(params.out[base + Int64(2)])
                        acc3 = Float32(params.out[base + Int64(3)])
                else:
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    acc2 = Float32(0.0)
                    acc3 = Float32(0.0)
                accum_base_ptr = Int64(params.accum.iterator.toint())
                stride_bytes = num_elems * Int64(4)
                w = Int32(0)
                while w < num_workers:
                    ptr = accum_base_ptr + Int64(w) * stride_bytes + elem_byte_off
                    v0, v1, v2, v3 = ld_global_f32x4(ptr)
                    acc0 = acc0 + v0
                    acc1 = acc1 + v1
                    acc2 = acc2 + v2
                    acc3 = acc3 + v3
                    w = w + 1
                if cutlass.const_expr(self.out_dtype is cutlass.Float32):
                    out_ptr = Int64(params.out.iterator.toint()) + elem_byte_off
                    st_global_f32x4(out_ptr, acc0, acc1, acc2, acc3)
                else:
                    params.out[base + Int64(0)] = self.out_dtype(acc0)
                    params.out[base + Int64(1)] = self.out_dtype(acc1)
                    params.out[base + Int64(2)] = self.out_dtype(acc2)
                    params.out[base + Int64(3)] = self.out_dtype(acc3)
            elif base < num_elems:
                for k in cutlass.range_constexpr(self.VEC):
                    idx = base + Int64(k)
                    if idx < num_elems:
                        acc = Float32(params.out[idx]) if cutlass.const_expr(self.accumulate) else Float32(0.0)
                        w = Int32(0)
                        while w < num_workers:
                            acc = acc + params.accum[Int64(w) * num_elems + idx]
                            w = w + 1
                        params.out[idx] = self.out_dtype(acc)

            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        accum: cute.Tensor,
        out: cute.Tensor,
        num_workers: Int32,
        stream: cuda.CUstream,
    ):
        num_elems = Int64(out.shape[0])
        num_ctas = Int32((num_elems + Int64(self.ELEMS_PER_CTA - 1)) // Int64(self.ELEMS_PER_CTA))
        bound = self.work.bind((num_ctas, 1, 1), None, None)
        params = _ReduceParams(accum=accum, out=out, num_workers=num_workers, num_elems=num_elems)
        self._launch(params, bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def _launch(self, params: _ReduceParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def compile_deterministic_reduce(out_dtype: type, *, accumulate: bool = False, checked: bool = False):
    """Compile and cache :class:`DeterministicAccumReduceKernel` for ``out_dtype``."""
    op = DeterministicAccumReduceKernel(out_dtype, accumulate=accumulate, checked=checked)
    n_accum = cute.sym_int64()
    n_out = cute.sym_int64()
    fake_accum = make_fake_compact_tensor(cutlass.Float32, (n_accum,), assumed_align=16)
    fake_out = make_fake_compact_tensor(out_dtype, (n_out,), assumed_align=16)
    return compile_tvm_ffi(
        op,
        fake_accum,
        fake_out,
        Int32(1),
        name="deterministic_accum_reduce",
        gpu_arch=get_compile_target().gpu_arch,
    )


def reduce_deterministic_accum(
    accum: torch.Tensor,
    out: torch.Tensor,
    num_workers: int | None = None,
    *,
    accumulate: bool = False,
    checked: bool = False,
) -> torch.Tensor:
    """Deterministically sum ``accum[:num_workers]`` (FP32) into ``out`` in fixed worker order.

    ``accum`` must be contiguous with shape ``(W, *out.shape)`` and dtype ``torch.float32``;
    ``out`` must be contiguous with dtype ``bf16``, ``fp16``, or ``fp32``. When
    ``accumulate=True``, the existing contents of ``out`` are added before worker 0.
    """
    if accum.dtype != torch.float32:
        raise ValueError(f"accum must be float32, got {accum.dtype}")
    if accum.device != out.device:
        raise ValueError(f"accum.device={accum.device} must match out.device={out.device}")
    if not accum.is_contiguous() or not out.is_contiguous():
        raise ValueError("accum and out must be contiguous")
    if accum.ndim < 1:
        raise ValueError(f"accum must have at least 1 dimension (W, *out.shape), got {accum.shape}")
    w = int(accum.shape[0]) if num_workers is None else int(num_workers)
    if w <= 0 or w > accum.shape[0]:
        raise ValueError(f"num_workers={w} out of range for accum.shape[0]={accum.shape[0]}")
    if tuple(accum.shape[1:]) != tuple(out.shape):
        raise ValueError(f"accum.shape[1:]={tuple(accum.shape[1:])} must match out.shape={tuple(out.shape)}")
    num_elems = out.numel()
    if num_elems == 0:
        return out
    if accum.data_ptr() % 16 != 0 or out.data_ptr() % 16 != 0:
        raise ValueError("accum and out must be 16-byte aligned")
    # Reject overlapping memory between accum[:w] and out (writing out would corrupt unread worker slices).
    a_start = accum.data_ptr()
    a_end = a_start + w * num_elems * accum.element_size()
    o_start = out.data_ptr()
    o_end = o_start + num_elems * out.element_size()
    if a_start < o_end and o_start < a_end:
        raise ValueError("accum and out must not overlap in memory")
    out_dtype = _TORCH_TO_CUTLASS.get(out.dtype)
    if out_dtype is None:
        raise ValueError(f"unsupported out.dtype={out.dtype}")
    with compile_target_scope(detect_compile_target(accum.device)):
        fn = compile_deterministic_reduce(out_dtype, accumulate=accumulate, checked=checked)
    with torch.cuda.device(accum.device):
        fn(accum.view(-1), out.view(-1), w)
    return out
