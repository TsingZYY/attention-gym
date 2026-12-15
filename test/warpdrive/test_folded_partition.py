from dataclasses import dataclass

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Int32, cute

from attn_gym.warpdrive import (
    CtaPair,
    FoldedPartition,
    LastEntry,
    Local,
    Raster,
    SingleCta,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.scheduling import INT32_MAX, _HostProblem

_REQUIRES_SM100 = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive primitives need SM100-family")


@pytest.mark.parametrize(
    "total,max_ctas",
    [(0, 8), (1, 1), (1, 8), (2, 3), (3, 3), (5, 3), (6, 3), (7, 4), (13, 5), (100, 8), (101, 16), (257, 148)],
)
def test_folded_partition_host_bijection_and_balance(total, max_ctas):
    rows = WorkStream(mapping=Raster(), schedule=FoldedPartition()).assignment((total, 1, 1), max_ctas=max_ctas)
    seen, counts = [], []
    for cta_items in rows:
        indices = [idx for idx, _ in cta_items]
        assert indices == sorted(indices), f"non-ascending indices for CTA: {indices}"
        seen.extend(indices)
        counts.append(len(indices))
    assert sorted(seen) == list(range(total))
    if total > 0:
        assert max(counts) - min(counts) <= 1, f"unbalanced counts: {counts}"


def test_folded_partition_mirror_multi_axis_and_int32_bounds():
    stream = WorkStream(mapping=Raster(), schedule=FoldedPartition())
    per_cta = [[idx for idx, _ in r] for r in stream.assignment((16, 1, 1), max_ctas=4)]
    assert per_cta == [[0, 1, 14, 15], [2, 3, 12, 13], [4, 5, 10, 11], [6, 7, 8, 9]]

    rows = stream.assignment((8, 2, 3), max_ctas=2)
    assert len(rows) == 2 * 2 * 3
    seen = {(m, n, li) for cta_items in rows for idx, (m, n, li) in cta_items if idx == m}
    assert seen == {(m, n, li) for m in range(8) for n in range(2) for li in range(3)}

    sched = FoldedPartition()
    assert sched.index_limit(INT32_MAX, 148, 1) == INT32_MAX
    for u in (0, 1, 74, 147):
        prob = _HostProblem((INT32_MAX, 1, 1), INT32_MAX, 1, 148, u)
        first = sched.first_index(prob)
        assert 0 <= first < INT32_MAX and first < sched.next_index(first, prob) <= INT32_MAX
    with pytest.raises(ValueError, match="Int32"):
        _FoldedRecordKernel(pair=True).work.assignment((2**30, 1, 1), max_ctas=2**31)


@dataclass(frozen=True)
class _RecordParams:
    owner_out: cute.Tensor
    order_out: cute.Tensor
    hits_out: cute.Tensor


class _FoldedRecordKernel(WarpSpecialized):
    def __init__(self, *, pair: bool = False, limited: bool = False):
        self.limited = limited
        self.cluster = CtaPair() if pair else SingleCta()
        self.work = WorkStream(mapping=Raster(), schedule=FoldedPartition())

    @role(0)
    @cute.jit
    def record(self, params: _RecordParams, local: Local, work: WorkCursor):
        unit = cute.arch.block_idx()[0] // self.cluster.size
        rank = cute.arch.block_idx()[0] % self.cluster.size
        step = Int32(0)
        while work.valid:
            m, n, li = work.item
            if local.tid == 0:
                params.owner_out[rank, li, n, m] = unit
                params.order_out[rank, li, n, m] = step
                cute.arch.atomic_add(params.hits_out.iterator + m, Int32(1))
            step = step + 1
            work.advance()
        return work

    @cute.jit
    def __call__(
        self,
        owner_out: cute.Tensor,
        order_out: cute.Tensor,
        hits_out: cute.Tensor,
        total_m: Int32,
        total_n: Int32,
        total_l: Int32,
        limit_buf: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        lim = LastEntry(limit_buf) if cutlass.const_expr(self.limited) else None
        bound = self.work.bind((total_m, total_n, total_l), workspace, max_ctas, limit=lim)
        self._launch(_RecordParams(owner_out, order_out, hits_out), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def _launch(self, params: _RecordParams, bound):
        self.begin_roles(work=bound)
        self.run_roles(params)


@jit_cache
def _compile_record(pair: bool, limited: bool, checked: bool):
    op = _FoldedRecordKernel(pair=pair, limited=limited, checked=checked)
    cs = 2 if pair else 1
    m, n, li, w = (cute.sym_int() for _ in range(4))
    i32 = lambda *shape: make_fake_compact_tensor(cutlass.Int32, shape)
    return compile_tvm_ffi(
        op,
        i32(cs, li, n, m),
        i32(cs, li, n, m),
        i32(m),
        Int32(1),
        Int32(1),
        Int32(1),
        i32(1),
        i32(w),
        Int32(1),
        name="folded_record_probe",
    )


@_REQUIRES_SM100
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize(
    "space,max_ctas,checked",
    [((0, 1, 1), 8, True), ((1, 1, 1), 8, True), ((5, 1, 1), 6, True), ((37, 2, 3), 8, True), ((128, 1, 1), 16, False)],
)
def test_folded_partition_gpu_matches_host(pair, space, max_ctas, checked):
    tm, tn, tl = space
    op = _FoldedRecordKernel(pair=pair, checked=checked)
    cs, buf_m = op.cluster.size, max(tm, 4)
    owner = torch.full((cs, tl, tn, buf_m), -1, dtype=torch.int32, device="cuda")
    order = torch.full((cs, tl, tn, buf_m), -1, dtype=torch.int32, device="cuda")
    hits = torch.zeros((buf_m,), dtype=torch.int32, device="cuda")
    ws, _ = op.work.launch_args(owner.device, max_ctas=max_ctas)
    _compile_record(pair, False, checked)(
        owner, order, hits, tm, tn, tl, torch.zeros((1,), dtype=torch.int32, device="cuda"), ws, max_ctas
    )
    if tm == 0:
        assert torch.all(owner == -1) and torch.all(order == -1) and torch.all(hits == 0)
        return
    expected = op.work.assignment(space, max_ctas=max_ctas)
    units = len(expected) // (cs * tn * tl)
    exp_owner = torch.full((cs, tl, tn, tm), -1, dtype=torch.int32)
    exp_order = torch.full((cs, tl, tn, tm), -1, dtype=torch.int32)
    for cta_idx, items in enumerate(expected):
        rank, unit = cta_idx % cs, (cta_idx // cs) % units
        for step, (_, (m, n, li)) in enumerate(items):
            exp_owner[rank, li, n, m], exp_order[rank, li, n, m] = unit, step
    torch.testing.assert_close(owner[..., :tm].cpu(), exp_owner)
    torch.testing.assert_close(order[..., :tm].cpu(), exp_order)
    assert torch.all(hits[:tm] == cs * tn * tl)


@_REQUIRES_SM100
@pytest.mark.parametrize("limit_val", [0, 10, 50])
def test_folded_partition_with_last_entry_limit(limit_val):
    total, max_ctas = 100, 4
    op = _FoldedRecordKernel(pair=False, limited=True, checked=True)
    owner = torch.full((1, 1, 1, total), -1, dtype=torch.int32, device="cuda")
    order = torch.full((1, 1, 1, total), -1, dtype=torch.int32, device="cuda")
    hits = torch.zeros((total,), dtype=torch.int32, device="cuda")
    ws, _ = op.work.launch_args(owner.device, max_ctas=max_ctas)
    _compile_record(False, True, True)(
        owner, order, hits, total, 1, 1, torch.tensor([limit_val], dtype=torch.int32, device="cuda"), ws, max_ctas
    )
    assert torch.all(hits[:limit_val] == 1) and torch.all(hits[limit_val:] == 0)
    owner_1d, order_1d = owner.view(-1), order.view(-1)
    assert torch.all(owner_1d[limit_val:] == -1) and torch.all(order_1d[limit_val:] == -1)
    owner_cpu, order_cpu = owner_1d[:limit_val].cpu().tolist(), order_1d[:limit_val].cpu().tolist()
    for u in range(max_ctas):
        steps = [order_cpu[i] for i in range(limit_val) if owner_cpu[i] == u]
        assert steps == list(range(len(steps)))
