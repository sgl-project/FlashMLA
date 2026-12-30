import pytest
import torch

import flash_mla

D = 256
FP8_ROW_BYTES = 528


@pytest.fixture
def blackwell() -> torch.Generator:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Sparse MQA prefill requires SM100 (Blackwell)")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    return gen


def pack_mqa_fp8_kv(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize bf16 [s_kv, 1, 512] ([K | V]) rows into 528-byte FP8 rows."""
    assert kv.dim() == 3 and kv.shape[1:] == (1, 512)
    s_kv = kv.shape[0]
    groups = kv.reshape(s_kv, 4, 128).float()
    scale = groups.abs().amax(-1).clamp_min(448.0 * 1e-4) / 448.0
    scale = ((scale.view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    quant = (groups / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    decoded = (quant.float() * scale[..., None]).reshape(s_kv, 1, 512).bfloat16()
    packed = torch.cat(
        (quant.view(torch.uint8).reshape(s_kv, 512), scale.view(torch.uint8)), -1
    )
    return packed.reshape(s_kv, 1, FP8_ROW_BYTES), decoded


def sparse_mqa_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    chunks = []
    for i in range(0, q.shape[0], 256):
        qi = q[i : i + 256]
        idx = indices[i : i + 256].squeeze(1).long()
        invalid = (idx < 0) | (idx >= kv.shape[0])
        if lengths is not None:
            invalid |= (
                torch.arange(idx.shape[-1], device=q.device)
                >= lengths[i : i + 256, None]
            )
        gathered = kv.squeeze(1)[idx.clamp(0, kv.shape[0] - 1)].float()
        logits = (qi.float() @ gathered[..., :D].transpose(-1, -2)) * scale
        logits = logits.masked_fill(invalid[:, None, :], -torch.inf)
        lse = logits.logsumexp(-1)
        maximum = logits.amax(-1)
        denom = lse if sink is None else torch.logaddexp(lse, sink)
        denom = denom.masked_fill(denom == -torch.inf, torch.inf)
        out = torch.exp(logits - denom[..., None]) @ gathered[..., D : 2 * D]
        chunks.append((out.bfloat16(), maximum, lse.masked_fill(lse == -torch.inf, torch.inf)))
    return [torch.cat(parts) for parts in zip(*chunks)]


def _make_inputs(
    generator: torch.Generator, heads: int, s_q: int, topk: int, features: bool
):
    s_kv = 4096
    q = torch.randn(s_q, heads, D, device="cuda", dtype=torch.bfloat16, generator=generator)
    kv = torch.randn(s_kv * 2, 1, 2 * D, device="cuda", dtype=torch.float32, generator=generator)
    magnitude = (
        torch.randint(-12, 1, (s_kv * 2, 1, 4, 1), device="cuda", generator=generator)
        .float()
        .exp2()
    )
    kv = (kv.view(s_kv * 2, 1, 4, 128) * magnitude).view(s_kv * 2, 1, 2 * D).bfloat16()
    packed, decoded = pack_mqa_fp8_kv(kv)
    packed, decoded = (packed[::2], decoded[::2]) if features else (packed[:s_kv], decoded[:s_kv])
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device="cuda", dtype=torch.int32, generator=generator)
    indices[::2, :, ::3] = -1
    indices[1::4, :, topk // 2 :] = -1
    if s_q > 1:
        indices[s_q // 2] = -1
    indices[1::3, :, 5::7] = s_kv
    lengths = None
    if features:
        lengths = torch.randint(0, topk + 1, (s_q,), device="cuda", dtype=torch.int32, generator=generator)
        lengths[: min(s_q, 5)] = torch.tensor(
            [topk, 0, 1, 129, topk - 1], device="cuda", dtype=torch.int32
        )[:s_q]
    sink = torch.linspace(-2, 8, heads, device="cuda") if features else None
    if sink is not None and heads > 1:
        sink[0], sink[1] = torch.inf, -torch.inf
    return q, packed, decoded, indices, sink, lengths


@pytest.mark.parametrize("heads", [16, 32, 64, 96, 128])
@pytest.mark.parametrize("s_q,topk", [(1, 2048), (32, 2048), (13, 384), (300, 1024)])
@pytest.mark.parametrize("features", [False, True])
def test_sparse_mqa_fp8_and_bf16(
    blackwell: torch.Generator, heads: int, s_q: int, topk: int, features: bool
) -> None:
    q, packed, decoded, indices, sink, lengths = _make_inputs(
        blackwell, heads, s_q, topk, features
    )
    out_buf = torch.empty(s_q, heads, D, device="cuda", dtype=torch.bfloat16)
    fp8 = flash_mla.flash_mla_sparse_mqa_fp8_fwd(
        q,
        packed,
        indices,
        D**-0.5,
        attn_sink=sink,
        topk_length=lengths,
        out=out_buf if features else None,
    )
    if features:
        assert fp8[0].data_ptr() == out_buf.data_ptr()
    bf16 = flash_mla.flash_mla_sparse_mqa_fwd(
        q, decoded, indices, D**-0.5, attn_sink=sink, topk_length=lengths
    )
    ref = sparse_mqa_reference(q, decoded, indices, D**-0.5, sink, lengths)
    for actual, expected in zip(fp8, ref):
        torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=2e-2)
    for actual, expected in zip(fp8, bf16):
        if heads <= 64:
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual.float(), expected.float(), atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("heads,s_q", [(16, 64), (128, 1)])
def test_sparse_mqa_split_epilogue(blackwell, heads, s_q):
    q, packed, decoded, indices, _, _ = _make_inputs(blackwell, heads, s_q, 1024, False)
    ref = sparse_mqa_reference(q, decoded, indices, D**-0.5)
    for fwd, kv in ((flash_mla.flash_mla_sparse_mqa_fwd, decoded),
                    (flash_mla.flash_mla_sparse_mqa_fp8_fwd, packed)):
        for _ in range(8):
            result = fwd(q, kv, indices, D**-0.5, num_splits=4)
            for actual, expected in zip(result, ref):
                torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("heads", [1, 7, 65, 127])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_sparse_mqa_fp8_odd_heads_and_splits(
    blackwell: torch.Generator, heads: int, num_splits: int
) -> None:
    q, packed, decoded, indices, sink, lengths = _make_inputs(
        blackwell, heads, 32, 1024, True
    )
    fp8 = flash_mla.flash_mla_sparse_mqa_fp8_fwd(
        q,
        packed,
        indices,
        D**-0.5,
        attn_sink=sink,
        topk_length=lengths,
        num_splits=num_splits,
    )
    ref = sparse_mqa_reference(q, decoded, indices, D**-0.5, sink, lengths)
    for actual, expected in zip(fp8, ref):
        torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("strided", [False, True])
def test_sparse_mqa_fp8_gather_and_workspace_prefill(
    blackwell: torch.Generator, strided: bool
) -> None:
    q, packed, decoded, indices, sink, lengths = _make_inputs(
        blackwell, 64, 128, 1024, strided
    )
    s_kv = packed.shape[0]
    context = torch.randperm(s_kv, device="cuda", generator=blackwell)[:2000].int()
    workspace = flash_mla.sparse_mqa_fp8_gather_bf16(packed, context)
    assert torch.equal(workspace, decoded[context.long()])

    pos = torch.randint(-1, 2000, indices.shape, device="cuda", dtype=torch.int32, generator=blackwell)
    cache_idx = torch.where(pos >= 0, context[pos.clamp(min=0).long()], -1)
    via_ws = flash_mla.flash_mla_sparse_mqa_fwd(
        q, workspace, pos, D**-0.5, attn_sink=sink, topk_length=lengths
    )
    direct = flash_mla.flash_mla_sparse_mqa_fp8_fwd(
        q, packed, cache_idx, D**-0.5, attn_sink=sink, topk_length=lengths
    )
    for actual, expected in zip(via_ws, direct):
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("heads", [16, 96])
def test_sparse_mqa_fp8_split_cuda_graph(blackwell: torch.Generator, heads: int) -> None:
    q, packed, decoded, indices, sink, lengths = _make_inputs(
        blackwell, heads, 32, 2048, True
    )
    out = torch.empty(32, heads, D, device="cuda", dtype=torch.bfloat16)

    def run():
        return list(
            flash_mla.flash_mla_sparse_mqa_fp8_fwd(
                q,
                packed,
                indices,
                D**-0.5,
                attn_sink=sink,
                topk_length=lengths,
                out=out,
                num_splits=4,
            )
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    out.zero_()
    q.copy_(torch.randn(q.shape, device="cuda", dtype=q.dtype, generator=blackwell))
    graph.replay()
    torch.cuda.synchronize()
    ref = sparse_mqa_reference(q, decoded, indices, D**-0.5, sink, lengths)
    for actual, expected in zip(captured, ref):
        torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=2e-2)


@pytest.mark.parametrize("num_splits", [1, 2])
def test_sparse_mqa_clamps_lengths(blackwell, num_splits):
    q, packed, decoded, indices, _, _ = _make_inputs(blackwell, 128, 4, 256, False)
    lengths = torch.tensor([513, -1, 0, 257], device="cuda", dtype=torch.int32)
    for fwd, kv in ((flash_mla.flash_mla_sparse_mqa_fwd, decoded),
                    (flash_mla.flash_mla_sparse_mqa_fp8_fwd, packed)):
        actual = fwd(q, kv, indices, D**-0.5, topk_length=lengths, num_splits=num_splits)
        expected = fwd(q, kv, indices, D**-0.5, topk_length=lengths.clamp(0, 256), num_splits=num_splits)
        for a, b in zip(actual, expected):
            assert torch.equal(a, b)


def test_sparse_mqa_empty_and_dtype(blackwell):
    q, packed, decoded, indices, _, _ = _make_inputs(blackwell, 64, 2, 128, False)
    for fwd, kv in ((flash_mla.flash_mla_sparse_mqa_fwd, decoded),
                    (flash_mla.flash_mla_sparse_mqa_fp8_fwd, packed)):
        out, maximum, lse = fwd(q[:0], kv, indices[:0], 1.0)
        assert out.shape == q[:0].shape and maximum.shape == lse.shape == (0, 64)
        with pytest.raises(RuntimeError, match="nonempty KV"):
            fwd(q, kv[:0], indices, 1.0)
    with pytest.raises(ValueError, match="bfloat16"):
        flash_mla.flash_mla_sparse_mqa_fwd(q, decoded.float(), indices, 1.0)


@pytest.mark.parametrize("offset", [0, 1])
def test_sparse_mqa_alignment(blackwell, offset):
    q, packed, decoded, indices, _, _ = _make_inputs(blackwell, 64, 2, 128, False)

    def misaligned(x):
        if offset:
            return x.new_empty(x.numel() + 1)[1:].view_as(x)
        return x.new_empty((*x.shape[:-1], x.size(-1) + 1))[..., :-1]

    for fwd, kv in ((flash_mla.flash_mla_sparse_mqa_fwd, decoded),
                    (flash_mla.flash_mla_sparse_mqa_fp8_fwd, packed)):
        with pytest.raises(RuntimeError, match="q rows"):
            fwd(misaligned(q), kv, indices, 1.0)
        with pytest.raises(RuntimeError, match="kv rows"):
            fwd(q, misaligned(kv), indices, 1.0)
        with pytest.raises(RuntimeError, match="indices rows"):
            fwd(q, kv, misaligned(indices), 1.0)


def test_sparse_mqa_device_and_zero_scale():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    current = torch.cuda.current_device()
    device = torch.device("cuda", (current + 1) % torch.cuda.device_count())
    kv = torch.zeros(1, 1, FP8_ROW_BYTES, device=device, dtype=torch.uint8)
    rows = torch.tensor([0, -1, 1], device=device, dtype=torch.int32)
    q = torch.ones(1, 64, D, device=device, dtype=torch.bfloat16)
    indices = torch.full((1, 1, 128), -1, device=device, dtype=torch.int32)
    indices[0, 0, 0] = 0
    if torch.cuda.get_device_capability(device)[0] != 10:
        with pytest.raises(RuntimeError, match="SM100f"):
            flash_mla.sparse_mqa_fp8_gather_bf16(kv, rows)
        with pytest.raises(RuntimeError, match="SM100f"):
            flash_mla.flash_mla_sparse_mqa_fp8_fwd(q, kv, indices, 1.0)
    else:
        gathered = flash_mla.sparse_mqa_fp8_gather_bf16(kv, rows)
        assert gathered.device == device and not gathered.count_nonzero()
        for tensor in flash_mla.flash_mla_sparse_mqa_fp8_fwd(q, kv, indices, 1.0):
            assert tensor.device == device and not tensor.count_nonzero()
    assert torch.cuda.current_device() == current
