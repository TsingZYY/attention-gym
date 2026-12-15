"""Numerical, tape, and dynamic-shape contracts of native sparse MLA forward."""

import inspect
import math

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import (
    SparseMlaFwdKernel,
    compile_sparse_mla_fwd,
    sparse_mla_fwd,
)

pytestmark = pytest.mark.usefixtures("requires_blackwell")
BF16 = torch.bfloat16


def _operands(b: int, s: int, h: int, rope: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Dyadic inputs give exact FP32 dot products. Splitting storage also exercises non-compact
    # head/sequence strides and, for the RoPE suffix, a nonzero data-pointer offset.
    data = torch.randint(-16, 17, (b, h, s, 576 if rope else 520), device="cuda").to(BF16) * 0.125
    data = data.transpose(1, 2)
    return data[..., :512], data[..., 512:] if rope else None


def _indices(sq: int, sk: int, top_k: int) -> torch.Tensor:
    idx = torch.randint(max(1, sk - 1), (sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, ::4] = -1
    idx[:, 1::4] = sk
    idx[:, 2::29] = sk + 1000
    if sq > 2:
        idx[1] = -1
    return idx


def _assert_doc(q, kv, idx, qr, kr, sink, causal, scale, result):
    """Check one document against FP64 softmax over gathered keys plus a zero-valued sink."""
    out, lse, p, row_max, o_lo = result
    s, h = q.shape[:2]
    sk, top_k = len(kv), idx.shape[-1]
    assert out.shape == q.shape and out.dtype == BF16
    assert lse.shape == (s, h) and lse.dtype == torch.float32
    valid = (idx >= 0) & (idx < sk)
    if causal:
        valid &= idx <= torch.arange(s, device="cuda")[:, None] + sk - s

    # A zero-valued dummy row avoids dereferencing OOB indices and 0*NaN in the oracle itself.
    def gather(t):
        padded = torch.cat([t.squeeze(1), t.new_zeros((1, t.shape[-1]))])
        return padded[torch.where(valid, idx, sk)].double()

    values = gather(kv)
    scores = q.double() @ values.mT
    if qr is not None:
        scores += qr.double() @ gather(kr).mT
    scores.masked_fill_(~valid[:, None], -torch.inf)
    logits = scores * scale
    if sink is not None:
        logits = torch.cat([logits, sink.double()[None, :, None].expand(s, h, 1)], dim=-1)
    ref_lse = logits.logsumexp(-1)
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-6, rtol=1e-6)
    log_norm = ref_lse.masked_fill(ref_lse.isneginf(), 0)
    probs = (scores * scale - log_norm[..., None]).exp()
    ref = probs @ values
    # PV rounds P to BF16 before the FP32 reduction, then rounds O once. Bound both errors
    # pointwise, using sum(P*abs(V)) rather than abs(sum(P*V)) at cancellation points.
    u = torch.finfo(BF16).eps / 2
    abs_pv = probs @ values.abs()
    budget = (u + 3e-5) * abs_pv + u * ref.abs()
    torch.testing.assert_close(
        (out.double() - ref).abs().sub(budget).clamp_min(0), torch.zeros_like(ref), atol=0, rtol=0
    )

    if o_lo is not None:
        assert o_lo.shape == q.shape and o_lo.dtype == BF16 and o_lo.isfinite().all()
    if p is None:
        assert row_max is None
        return
    assert p.shape == (s, h, top_k) and p.dtype == BF16
    assert row_max.shape == (s, top_k // 128, h) and row_max.dtype == torch.float32
    groups = scores.unflatten(-1, (-1, 128))
    # Blocks are visited in descending order. The tape stores the *unscaled running maximum*,
    # not a block-local max, and uses a safe zero before the first valid key.
    running = groups.amax(-1).flip([-1]).cummax(-1).values.flip([-1])
    safe = running.masked_fill(running.isneginf(), 0)
    torch.testing.assert_close(row_max.double(), safe.transpose(1, 2), atol=0, rtol=0)
    ref_p = ((groups - safe[..., None]) * scale).exp().flatten(-2).to(BF16)
    torch.testing.assert_close(p, ref_p, atol=0, rtol=torch.finfo(BF16).eps)
    # Reconstruct the pre-rounding PV with the *actual* BF16 weights the backward pass saves.
    # Only FP32 accumulation/normalization and the final residual rounding may differ.
    weights = p.double().unflatten(-1, (-1, 128)) * (safe * scale - log_norm[..., None]).exp()[..., None]
    pre_round = weights.flatten(-2) @ values
    err = (out.double() + o_lo.double() - pre_round).abs()
    budget = 3e-5 * abs_pv + u**2 * pre_round.abs()
    torch.testing.assert_close((err - budget).clamp_min(0), torch.zeros_like(ref), atol=0, rtol=0)


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize(
    "h,rope,top_k,causal,sink_dtype,tape",
    [
        (1, False, 128, False, None, True),
        (24, True, 256, True, BF16, False),
        (64, False, 384, False, torch.float32, False),
        (65, True, 512, True, None, True),
        (96, False, 2048, True, torch.float32, True),
        (128, True, 2048, False, BF16, True),
    ],
)
def test_batched(h, rope, top_k, causal, sink_dtype, tape, checked):
    b, sq, sk = 2, 5, 67
    q, qr = _operands(b, sq, h, rope)
    kv, kr = _operands(b, sk, 1, rope)
    idx = torch.stack([_indices(sq, sk, top_k) for _ in range(b)])
    kv[:, -1] = torch.nan  # Poison next to valid data must not affect any output.
    sink = torch.linspace(-12, 12, h, device="cuda").to(sink_dtype) if sink_dtype else None
    outputs = sparse_mla_fwd(
        q, kv, idx, q_rope=qr, k_rope=kr, causal=causal, attention_sink=sink, return_p=tape, checked=checked
    )
    assert [(t is not None) for t in outputs[2:]] == [tape] * 3
    for i in range(b):
        _assert_doc(
            q[i],
            kv[i],
            idx[i],
            qr[i] if rope else None,
            kr[i] if rope else None,
            sink,
            causal,
            (576 if rope else 512) ** -0.5,
            [t[i] if t is not None else None for t in outputs],
        )
    if checked:
        dtype = {None: None, BF16: cutlass.BFloat16, torch.float32: cutlass.Float32}[sink_dtype]
        op = SparseMlaFwdKernel.get_or_build(h, rope, causal, False, tape, tape, dtype, checked=True)
        checks = op.checks()
        assert checks.liveness in ("verified", "unverified"), op.describe()
        verified_tma = {"qv": "verified", "q": "verified"} if rope else {"qv": "verified"}
        assert {name: c.tma for name, c in checks.channels.items() if c.tma} == verified_tma, checks
        # Fail on any failed or unexpected unverified site; tolerate known-unverified hand-fenced sites.
        assert set(checks.aliases) <= {("Vt", "V")} and all(
            v in ("verified", "unverified") for v in checks.aliases.values()
        ), checks
        allowed_fences = {("v", "commit_fence"), ("s", "release_fence"), ("o", "release_fence")}
        if rope:
            allowed_fences.add(("k", "commit_fence"))
        assert set(checks.fences) <= allowed_fences and all(
            v in ("covered", "verified", "unverified") for v in checks.fences.values()
        ), checks


@pytest.mark.parametrize("rope,checked", [(False, False), (False, True), (True, False), (True, True)])
def test_varlen_local_indices_and_empty_documents(rope, checked):
    h, top_k = (24 if rope else 65), 384
    qlens, klens = [0, 2, 0, 5, 1, 3, 0], [5, 4, 0, 3, 0, 7, 2]
    q, qr = _operands(1, sum(qlens), h, rope)
    kv, kr = _operands(1, sum(klens), 1, rope)
    idx = torch.cat([_indices(sq, sk, top_k) for sq, sk in zip(qlens, klens)])
    cu_q, cu_k = [torch.tensor([0, *lens], device="cuda").cumsum(0, dtype=torch.int32) for lens in (qlens, klens)]
    # With Sk < Sq, bottom-right causal masking produces leading all-masked query rows.
    sink = torch.linspace(-20, 20, h, device="cuda") if rope else None
    outputs = sparse_mla_fwd(
        q[0],
        kv[0],
        idx,
        q_rope=qr[0] if rope else None,
        k_rope=kr[0] if rope else None,
        softmax_scale=0.03125,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        causal=True,
        attention_sink=sink,
        bwd_recompute_p=False,
        checked=checked,
    )
    assert all(t is not None for t in outputs)
    oq = ok = 0
    for sq, sk in zip(qlens, klens):
        qs, ks = slice(oq, oq + sq), slice(ok, ok + sk)
        if sq:
            _assert_doc(
                q[0, qs],
                kv[0, ks],
                idx[qs],
                qr[0, qs] if rope else None,
                kr[0, ks] if rope else None,
                sink,
                True,
                0.03125,
                [t[qs] for t in outputs],
            )
        oq += sq
        ok += sk


@pytest.mark.parametrize("checked", [False, True])
def test_exact_training_tape(checked):
    h, top_k = 65, 384
    q = torch.zeros(1, 2, h, 512, device="cuda", dtype=BF16)
    q[:, :, ::2, 0] = 1
    v = torch.ones(1, 3, 1, 512, device="cuda", dtype=BF16)
    v[0, :, 0, 0] = torch.tensor([0, 1, 2], device="cuda", dtype=BF16)
    v[0, 1, 0, 1::2] += 1 / 128
    idx = torch.full((1, 2, top_k), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, [0, 71, 137, 383]] = torch.tensor([2, 0, 0, 1], dtype=torch.int32, device="cuda")
    out, lse, p, row_max, o_lo = sparse_mla_fwd(q, v, idx, return_p=True, softmax_scale=math.log(2), checked=checked)
    # Even heads have weights [4,1,1,2]/8 and odd heads [1,1,1,1]/4.
    expected_max = torch.zeros_like(row_max)
    expected_max[0, 0, :, ::2] = torch.tensor([2, 1, 1], device="cuda")[:, None]
    expected_p = torch.zeros_like(p)
    expected_p[0, 0, :, [0, 71, 137, 383]] = 1
    expected_p[0, 0, ::2, 71] = 0.25
    expected_p[0, 0, ::2, 137] = 0.5
    exact = torch.zeros_like(out, dtype=torch.float32)
    exact[0, 0] = 1
    exact[0, 0, ::2, 0] = 1.25
    exact[0, 0, 1::2, 0] = 0.75
    exact[0, 0, :, 1::2] += 1 / 512
    for actual, expected in [
        (row_max, expected_max),
        (p, expected_p),
        (out, exact.to(BF16)),
        (o_lo, (exact - exact.to(BF16)).to(BF16)),
    ]:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert lse[0, 1].isneginf().all()


@pytest.mark.parametrize("tape", [False, True])
@pytest.mark.parametrize("value", [1000, 16000, 30000])
def test_identical_large_logits_give_unit_probabilities(value, tape):
    # Every logit equals the maximum, so each probability is exactly exp(0). At 16000 a
    # score is 512 * 16000**2 ~ 1.3e11, whose FP32 product with the scale rounds by ~2**9.
    q = torch.full((1, 1, 1, 512), value, device="cuda", dtype=BF16)
    idx = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    out, lse, p, row_max, o_lo = sparse_mla_fwd(q, q.clone(), idx, return_p=tape)
    score = 512 * q[0, 0, 0, 0].double() ** 2
    torch.testing.assert_close(out, q, atol=0, rtol=0)
    torch.testing.assert_close(lse.double(), (score * 512**-0.5 + math.log(128)).expand_as(lse), atol=0, rtol=1e-6)
    if tape:
        torch.testing.assert_close(p, torch.ones_like(p), atol=0, rtol=0)
        torch.testing.assert_close(row_max.double(), score.expand_as(row_max), atol=0, rtol=0)
        torch.testing.assert_close(o_lo, torch.zeros_like(o_lo), atol=0, rtol=0)


@pytest.mark.parametrize("causal,with_sink", [(False, False), (True, False), (True, True)])
def test_packed_capacity_past_last_document_is_empty(causal, with_sink):
    h = 24
    q, _ = _operands(1, 2, h, False)
    kv, _ = _operands(1, 128, 1, False)
    idx = torch.arange(128, device="cuda", dtype=torch.int32).expand(2, -1).contiguous()
    cu_q = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    # The word after cu_k is poison: reading cu_k[2] would give the padding token 2**30 keys.
    cu_k = torch.tensor([0, 128, 2**30], device="cuda", dtype=torch.int32)[:2]
    sink = torch.linspace(-3, 3, h, device="cuda") if with_sink else None
    outputs = sparse_mla_fwd(
        q[0], kv[0], idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, causal=causal, attention_sink=sink, return_p=True
    )
    _assert_doc(q[0, :1], kv[0], idx[:1], None, None, sink, causal, 512**-0.5, [t[:1] for t in outputs])
    out, lse, p, row_max, o_lo = (t[1] for t in outputs)
    for t in (out, p, row_max, o_lo):
        torch.testing.assert_close(t, torch.zeros_like(t), atol=0, rtol=0)
    expected_lse = sink if with_sink else torch.full_like(lse, -math.inf)
    torch.testing.assert_close(lse, expected_lse, atol=2e-6, rtol=1e-6)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_launches_on_operand_device():
    current = torch.cuda.current_device()
    other = (current + 1) % torch.cuda.device_count()
    torch.zeros(1, device=current)  # Initialize the ambient GPU's context as well.
    with torch.cuda.device(other):
        q, qr = _operands(1, 3, 24, True)
        kv, kr = _operands(1, 67, 1, True)
        idx = _indices(3, 67, 256)[None]
        expected = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
        torch.cuda.synchronize()
    actual = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    assert torch.cuda.current_device() == current
    torch.cuda.synchronize(other)
    for tensor, ref in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(tensor, ref, atol=0, rtol=0)


@pytest.mark.parametrize("sq,sk", [(0, 17), (3, 0)])
@pytest.mark.parametrize("with_sink", [False, True])
def test_empty_inputs(sq, sk, with_sink):
    q, _ = _operands(2, sq, 24, False)
    kv, _ = _operands(2, sk, 1, False)
    idx = torch.stack([_indices(sq, sk, 128) for _ in range(2)])
    sink = torch.arange(24, device="cuda", dtype=torch.float32) if with_sink else None
    outputs = sparse_mla_fwd(q, kv, idx, attention_sink=sink, return_p=True)
    assert all(t is not None for t in outputs)
    for i in range(2):
        _assert_doc(q[i], kv[i], idx[i], None, None, sink, False, 512**-0.5, [t[i] for t in outputs])


def test_recomputed_probabilities_save_only_output_residual():
    q = torch.zeros(1, 1, 1, 512, device="cuda", dtype=BF16, requires_grad=True)
    kv = torch.ones(1, 2, 1, 512, device="cuda", dtype=BF16)
    kv[:, 1] += 1 / 128
    idx = torch.zeros(1, 1, 128, dtype=torch.int32, device="cuda")
    idx[..., :32] = 1
    out, _, p, row_max, o_lo = sparse_mla_fwd(q, kv, idx)
    assert p is None and row_max is None
    torch.testing.assert_close(out, torch.ones_like(q), atol=0, rtol=0)
    torch.testing.assert_close(o_lo, torch.full_like(q, 1 / 512), atol=0, rtol=0)


@pytest.mark.parametrize("bad_dtype_operand", ["q", "kv", "qr", "kr"])
def test_float16_is_rejected(bad_dtype_operand):
    q, qr = _operands(1, 1, 1, True)
    kv, kr = _operands(1, 2, 1, True)
    tensors = {"q": q, "kv": kv, "qr": qr, "kr": kr}
    tensors[bad_dtype_operand] = tensors[bad_dtype_operand].half()
    with pytest.raises(ValueError):
        sparse_mla_fwd(
            tensors["q"], tensors["kv"], _indices(1, 2, 128)[None], q_rope=tensors["qr"], k_rope=tensors["kr"]
        )


@pytest.mark.parametrize("h,top_k", [(0, 128), (129, 128), (64, 0), (64, 129)])
def test_rejects_out_of_domain_head_counts_and_gather_sizes(h, top_k):
    q, _ = _operands(1, 1, h, False)
    kv, _ = _operands(1, 1, 1, False)
    with pytest.raises(ValueError):
        sparse_mla_fwd(q, kv, _indices(1, 1, top_k)[None])


def test_gaussian_training_tape_matches_fa4():
    fa = pytest.importorskip("flash_attn.cute.interface")
    if "gather_bwd_recompute_p" not in inspect.signature(fa._flash_attn_fwd).parameters:
        pytest.skip("installed FA4 lacks the sparse MLA training tape API")
    h = 65
    q, qr = _operands(2, 5, h, True)
    kv, kr = _operands(2, 53, 1, True)
    for t in (q, qr, kv, kr):
        t.normal_()
    idx = torch.stack([_indices(5, 53, 384) for _ in range(2)])
    sink = torch.linspace(-7, 11, h, device="cuda")
    expected = fa._flash_attn_fwd(
        q=qr,
        k=kr,
        v=kv,
        qv=q.detach().requires_grad_(True),
        gather_kv_indices=idx,
        learnable_sink=sink,
        causal=True,
        return_lse=True,
        pack_gqa=True,
        gather_bwd_recompute_p=False,
    )
    if len(expected) < 5 or expected[4] is None:
        pytest.skip("installed FA4 lacks the sparse MLA output residual")
    out, lse, p, row_max, o_lo = sparse_mla_fwd(
        q, kv, idx, q_rope=qr, k_rope=kr, causal=True, attention_sink=sink, return_p=True
    )
    ref_out, ref_lse, ref_p, ref_max, ref_lo = expected
    # FA4 folds the scaled maximum into an FMA bias, and this kernel centers before scaling,
    # so a probability may round to a neighbouring BF16 value. The maxima are the same bits.
    torch.testing.assert_close(row_max, ref_max, atol=0, rtol=0)
    torch.testing.assert_close(p, ref_p, atol=0, rtol=torch.finfo(BF16).eps)
    torch.testing.assert_close(lse, ref_lse, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(out.float() + o_lo.float(), ref_out.float() + ref_lo.float(), atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("packed", [False, True])
def test_one_compile_across_dynamic_shapes_and_pipeline_phases(packed):
    compile_sparse_mla_fwd.cache_clear()
    # 272 query tokens force persistent workers across tiles with odd block counts.
    shapes = [(1, 1, 1, 128), (3, 16, 17, 256), (16, 17, 16, 384), (2, 7, 33, 512)]
    for b, sq, sk, top_k in shapes:
        q = torch.zeros(b, sq, 24, 512, device="cuda", dtype=BF16)
        kv, _ = _operands(b, sk, 1, False)
        idx = torch.full((b, sq, top_k), -1, device="cuda", dtype=torch.int32)
        local = torch.arange(b * sq, device="cuda").reshape(b, sq) % sk
        idx[..., -1] = local
        expected = kv[torch.arange(b, device="cuda")[:, None], local].expand_as(q)
        cu_q = cu_k = None
        if b == 1:
            # TVM-FFI must accept int64 strides even when a singleton axis makes the storage small.
            kv = kv.as_strided(kv.shape, (2**31 + 32, *kv.stride()[1:]))
        if packed:
            q, kv, idx, expected = [t.flatten(0, 1) for t in (q, kv, idx, expected)]
            cu_q, cu_k = [torch.arange(b + 1, dtype=torch.int32, device="cuda") * s for s in (sq, sk)]
        out, lse, p, row_max, o_lo = sparse_mla_fwd(q, kv, idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)
        assert p is None and row_max is None and o_lo is None
    info = compile_sparse_mla_fwd.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == len(shapes), info


def test_tied_large_logit_sink_and_empty_row_sink_bits():
    """Merging sink in natural-logit units preserves exact 50/50 split and empty-row sink bits."""
    scale = 1.75
    q = torch.full((1, 1, 1, 512), 16000.0, device="cuda", dtype=BF16)
    kv = torch.full((1, 1, 1, 512), 16000.0, device="cuda", dtype=BF16)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0] = 0
    sink = torch.tensor([512.0 * (16000.0**2) * scale], device="cuda", dtype=torch.float32)
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=scale, attention_sink=sink)
    torch.testing.assert_close(out, torch.full_like(out, 8000.0), atol=64.0, rtol=1e-2)
    assert torch.isfinite(lse).all()

    # Empty row with special sink values preserves exact sink bits (including -0.0, +/-inf).
    sink4 = torch.tensor([-0.0, float("inf"), -float("inf"), -4.25], device="cuda", dtype=torch.float32)
    q4 = torch.ones((1, 1, 4, 512), device="cuda", dtype=BF16)
    empty_idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    out4, lse4, *_ = sparse_mla_fwd(q4, kv, empty_idx, softmax_scale=1.0, attention_sink=sink4)
    assert torch.count_nonzero(out4) == 0
    torch.testing.assert_close(lse4[0, 0].view(torch.int32), sink4.view(torch.int32), atol=0, rtol=0)


def test_inference_large_value_channel_does_not_overflow():
    """Always rescaling on max increase keeps P <= 1 so large finite BF16 values stay finite."""
    q = torch.zeros((1, 1, 1, 512), device="cuda", dtype=BF16)
    q[0, 0, 0, 0] = 1.0
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    kv[0, 0, 0, 0] = 0.0
    kv[0, 1, 0, 0] = 4.0
    kv[0, 1, 0, 1] = 2.0**124
    idx = torch.full((1, 1, 256), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0] = 0
    idx[0, 0, 128] = 1
    out_inf, lse_inf, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=1.0, save_o_lo=False)
    out_trn, lse_trn, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=1.0, save_o_lo=True)
    assert torch.isfinite(out_inf).all() and torch.isfinite(lse_inf).all()
    torch.testing.assert_close(out_inf, out_trn, atol=0, rtol=0)
    torch.testing.assert_close(lse_inf, lse_trn, atol=0, rtol=0)
