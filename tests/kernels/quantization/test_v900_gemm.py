# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical and dispatch regressions for V900."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.linear.scaled_mm import ppu
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.warmup import ppu_deep_gemm_warmup as warmup
from vllm.platforms import current_platform
from vllm.utils import ppu_deep_gemm as dg

pytestmark = pytest.mark.skipif(not current_platform.is_v900(), reason="requires V900")


def test_e8m0_all_bytes():
    raw = torch.arange(256, dtype=torch.uint8)
    bits = _upcast_e8m0_to_fp32(raw.cuda()).view(torch.int32).cpu()
    assert bits[0].item() == 0x00400000
    assert torch.equal(bits[1:-1], raw[1:-1].int() << 23)
    assert bits[-1].view(torch.float32).isnan()


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("k", [0, 511, 513, 2048, 4097, 8192])
def test_saturated_azp(k, dynamic):
    # Near cancellation exposes single-bit errors even after the BF16 cast.
    a = torch.full((16, k), 127, dtype=torch.int8)
    b = torch.full((32, k), 127, dtype=torch.int8).t()
    a[:, :1] = 126
    b[:1, ::2] = 126
    zp = torch.full((16, 1), 127, dtype=torch.int32)
    adj = b.sum(0, dtype=torch.int32)
    if dynamic:
        zp[::2] = 126
    else:
        adj *= 127
    sa = torch.full((16, 1) if dynamic else (1,), 0.25)
    sb = torch.linspace(0.5, 1, 32)
    bias = torch.arange(32).float() if dynamic else None
    exact = (a.long() - zp) @ b.long()
    ref = exact.float() * sa * sb
    if bias is not None:
        ref += bias
    out = ppu._int8_scaled_mm_azp_portable(
        a.cuda(),
        b.cuda(),
        sa.cuda(),
        sb.cuda(),
        adj.cuda(),
        zp.cuda() if dynamic else None,
        bias.cuda() if bias is not None else None,
        torch.bfloat16,
    )
    assert torch.equal(out.cpu(), ref.bfloat16())


def test_static_int8_folded_zero_point_overflow():
    k, n = 131072, 16
    config = ppu.Int8ScaledMMLinearLayerConfig(True, False, False)
    kernel = ppu.PPUInt8ScaledMMLinearKernel(config, ["w", "s", "i", "zp", "adj"])
    layer = torch.nn.Module()
    layer.logical_widths = [n]
    for name, tensor in (
        ("w", torch.full((n, k), -128, dtype=torch.int8)),
        ("s", torch.ones(1)),
        ("i", torch.ones(1)),
        ("zp", torch.tensor([-128], dtype=torch.int8)),
    ):
        layer.register_parameter(name, torch.nn.Parameter(tensor.cuda(), False))
    kernel.process_weights_after_loading(layer)
    assert layer.adj.dtype == torch.int64
    assert torch.all(layer.adj == 2**31)
    a = torch.full((2, k), -128, device="cuda", dtype=torch.int8)
    a[1, 0] = -127
    out = ppu._int8_scaled_mm_azp_portable(
        a, layer.w, layer.i, layer.s, layer.adj, None, None, torch.bfloat16
    )
    assert torch.all(out[0] == 0)
    assert torch.all(out[1] == -128)


def test_asymmetric_int8_compiled_dispatch(monkeypatch):
    config = ppu.Int8ScaledMMLinearLayerConfig(False, False, False)
    kernel = ppu.PPUInt8ScaledMMLinearKernel(config, ["w", "s", "i", "zp", "adj"])
    layer = torch.nn.Module()
    layer.w = torch.ones(16, 16, dtype=torch.int8, device="cuda")
    layer.s = torch.ones(1, device="cuda")
    layer.adj = torch.ones(16, dtype=torch.int32, device="cuda")

    # Isolate the compiled dispatch from the numerical tests above.
    def quant(x, scale, zp, symmetric):
        return x.to(torch.int8), layer.s, layer.adj

    def portable(a, b, sa, sb, adj, zp, bias, dtype):
        return a.to(dtype)

    monkeypatch.setattr(ppu.ops, "scaled_int8_quant", quant)
    monkeypatch.setattr(ppu, "_int8_scaled_mm_azp_portable", portable)
    forward = torch.compile(kernel.apply_weights, backend="eager", fullgraph=True)
    x = torch.ones(2, 16, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(forward(layer, x), x)


def test_asymmetric_int8_partial_tiles():
    gen = torch.Generator().manual_seed(7)
    m, n, k = 67, 79, 513
    a = torch.randint(-128, 128, (m, k), generator=gen, dtype=torch.int8)
    b = torch.randint(-128, 128, (n, k), generator=gen, dtype=torch.int8).t()
    zp = torch.arange(m, dtype=torch.int32)[:, None] - 32
    adj = b.sum(0, dtype=torch.int32)
    sa = torch.full((m, 1), 0.25)
    sb = torch.full((1,), 0.5)
    bias = torch.arange(n, dtype=torch.float32)
    ref = ((a.long() - zp) @ b.long()).float() * sa * sb + bias
    out = ppu._int8_scaled_mm_azp_portable(
        a.cuda(),
        b.cuda(),
        sa.cuda(),
        sb.cuda(),
        adj.cuda(),
        zp.cuda(),
        bias.cuda(),
        torch.float16,
    )
    assert torch.equal(out.cpu(), ref.half())


def test_compact_warmup_budget_and_sharding(monkeypatch):
    monkeypatch.setattr(warmup.envs, "VLLM_DEEP_GEMM_WARMUP", "full")
    assert warmup._grouped_fp8_m_values(513, 1, 8) == list(range(1, 514))
    monkeypatch.setattr(warmup.envs, "VLLM_DEEP_GEMM_WARMUP", "relax")
    values = warmup._grouped_fp8_m_values(65536, 1, 1)
    assert {1, 127, 128, 129, 65536} <= set(values)
    assert len(values) <= 32
    assert warmup._grouped_fp8_m_values(0, 1, 4) == []
    assert warmup._grouped_fp8_m_values(384, 128, 8) == [128, 256, 384]
    grouped = warmup._grouped_fp8_m_values(65535, 1, 256)
    assert grouped[-1] == 65535 and len(grouped) <= 32
    assert {63, 64, 65, 127, 128, 129} <= {(m + 255) // 256 for m in grouped}
    for size in (3, 64):
        merged = []
        for rank in range(size):
            monkeypatch.setattr(warmup, "_LOCAL_RANK_INFO", (rank, size))
            merged.extend(warmup._shard_m_values_chunked(values))
        assert merged == values


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("entry", [False, True])
@pytest.mark.parametrize("transform", [False, True])
def test_mxfp4_requires_layout(monkeypatch, masked, entry, transform):
    monkeypatch.setattr(dg, "_lazy_init", lambda: None)
    monkeypatch.setattr(dg, "is_deep_gemm_supported", lambda: True)
    attr = "_fp4_grouped_masked_impl" if masked else "_fp4_grouped_nopad_impl"
    monkeypatch.setattr(dg, attr, int if entry else None)
    monkeypatch.setattr(
        dg, "_transform_sf_into_required_layout_impl", int if transform else None
    )
    assert dg.supports_grouped_gemm("mxfp4", masked=masked) == (entry and transform)
    if not transform:
        with pytest.raises(RuntimeError, match="transform_sf"):
            dg.preprocess_mxfp4_scales(torch.ones(1, 1, 1, dtype=torch.uint8))


@pytest.mark.parametrize("counts", [[0, 0, 0], [1, 0, 128], [7], [3, 3, 3]])
def test_compact_dispatch(monkeypatch, counts):
    calls = []
    monkeypatch.setattr(dg, "_lazy_init", lambda: None)
    monkeypatch.setattr(dg, "_fp8_compact", True)
    monkeypatch.setattr(
        dg, "_fp8_grouped_nopad_impl", lambda *args, **kw: calls.append(args)
    )
    m, e = sum(counts), len(counts)
    a = (torch.empty(m, 128), torch.empty(m, 1))
    b = (torch.empty(e, 128, 128), None)
    out = torch.empty(m, 128)
    raw = torch.tensor(counts, dtype=torch.int32)
    dg.m_grouped_fp8_gemm_nt_nopad(a, b, out, None, raw)
    if m:
        assert calls[0][3] is raw and calls[0][4] == (m + e - 1) // e
    else:
        assert not calls
    with pytest.raises(ValueError, match="counts"):
        dg.m_grouped_fp8_gemm_nt_nopad(a, b, out, None, raw.long())


def test_grouped_fp8_on_device():
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )

    counts = [3, 0, 129, 5]
    # Compact builds consume raw counts. Contiguous builds require a
    # row map and aligned expert segments instead.
    align, _ = dg.get_mk_alignment_for_contiguous_layout(is_blockwise=True)
    sizes = [(count + align - 1) // align * align for count in counts]
    capacity, n, k = sum(sizes) + max(16, align), 128, 256
    rows = torch.full((capacity,), -1, dtype=torch.int32, device="cuda")
    start = 0
    for expert, size in enumerate(sizes):
        rows[start : start + size] = expert
        start += size
    gen = torch.Generator().manual_seed(17)
    x = torch.randint(-2, 3, (capacity, k), generator=gen).float()
    w = torch.randint(-2, 3, (len(counts), n, k), generator=gen).float()
    xs = torch.tensor([0.25, 0.5]).repeat(capacity, 1)
    ws = torch.tensor([0.5, 1.0, 2.0, 0.25]).view(-1, 1, 1).repeat(1, 1, 2)
    weight = deepgemm_post_process_fp8_weight_block(
        w.cuda().to(torch.float8_e4m3fn), ws.cuda(), (128, 128), False
    )
    out = torch.empty(capacity, n, device="cuda", dtype=torch.bfloat16)
    dg.m_grouped_fp8_gemm_nt_nopad(
        (x.cuda().to(torch.float8_e4m3fn), xs.cuda()),
        weight,
        out,
        rows,
        torch.tensor(counts, device="cuda", dtype=torch.int32),
    )
    # Check only live rows, excluding padding and spare output capacity.
    scaled = x * xs.repeat_interleave(128, dim=-1)
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        ref = scaled[start:end] @ (w[expert] * ws[expert, 0, 0]).T
        torch.testing.assert_close(out[start:end].cpu(), ref.bfloat16(), rtol=0, atol=0)
        start += sizes[expert]


@pytest.mark.parametrize("lengths", [[[0]], [[0, 0], [0, 0]], [[0, 4], [8, 0]]])
def test_scheduler_does_not_mutate_decode_lengths(monkeypatch, lengths):
    monkeypatch.setattr(dg, "_lazy_init", lambda: None)
    monkeypatch.setattr(dg, "_get_paged_mqa_logits_metadata_impl", lambda x, k, s: x)
    x = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    result = dg.get_paged_mqa_logits_metadata(x, 64, 128, (1, 64, 128, 4))
    assert x.tolist() == lengths
    assert result.any()
    if x.any():
        assert torch.equal(result, x)
    with pytest.raises(ValueError, match="nonempty"):
        dg.get_paged_mqa_logits_metadata(x[:0], 64, 128)


@pytest.mark.parametrize(
    "cls", [ppu.PPUCutlassFp8BlockScaledMMKernel, ppu.PPUDeepGemmFp8BlockScaledMMKernel]
)
def test_empty_block_fp8(cls):
    layer = SimpleNamespace(
        config=SimpleNamespace(out_dtype=torch.bfloat16), is_v900=True
    )
    a = torch.empty(0, 128, device="cuda")
    b = torch.empty(256, 128, device="cuda")
    out = cls.apply_block_scaled_mm(layer, a, b, None, None)
    assert out.shape == (0, 256) and out.dtype == torch.bfloat16

    kernel = cls.__new__(cls)
    kernel.config = layer.config
    kernel.is_v900 = True
    kernel.quant_fp8 = lambda *args, **kwargs: pytest.fail("empty input quantized")
    module = torch.nn.Module()
    module.weight = b.to(torch.float8_e4m3fn)
    x = torch.empty(2, 0, 128, dtype=torch.bfloat16, device="cuda")
    out = kernel.apply_weights(module, x)
    assert out.shape == (2, 0, 256) and out.dtype == torch.bfloat16


def test_dense_bf16():
    if not dg.bf16_dense_deepgemm_available():
        pytest.skip("BF16 dense entry unavailable")
    x = torch.randn(2, 128, 16, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    w = torch.randn(128, 128, dtype=x.dtype, device=x.device)
    bias = torch.randn(128, device=x.device)
    out = dg.bf16_dense_linear(x, w, bias)
    ref = (x.cpu().float() @ w.cpu().float().T).bfloat16() + bias.cpu()
    torch.testing.assert_close(out.cpu(), ref, atol=0.125, rtol=0.01)
    assert dg.bf16_dense_linear(x[:0], w).shape == (0, 16, 128)


def test_expert_map_with_empty_expert_and_invalid_routes():
    from vllm.model_executor.layers.fused_moe.ppu_deep_gemm_utils import (
        deepgemm_moe_permute,
    )

    routes = torch.tensor([[2, -1], [0, 1], [2, 0]], dtype=torch.int32)
    mapping = torch.tensor([2, -1, 0, 1], dtype=torch.int32)
    x = torch.arange(3 * 128).reshape(3, 128).bfloat16()
    packed, _, rows, inverse, counts = deepgemm_moe_permute(
        x.cuda(),
        None,
        routes.cuda(),
        3,
        mapping.cuda(),
        None,
        is_block_wise_quant=False,
    )
    assert counts.tolist() == [2, 0, 2]
    assert (rows >= 0).sum().item() == 4
    for i, j in [(0, 0), (1, 0), (2, 0), (2, 1)]:
        offset = inverse[i, j].item()
        assert rows[offset].item() == mapping[routes[i, j]].item()
        assert torch.equal(packed[offset].cpu(), x[i])


@pytest.mark.parametrize("masked", [False, True])
def test_grouped_mxfp4_with_bias(masked):
    if not dg.supports_grouped_gemm("mxfp4", masked=masked):
        pytest.skip("MXFP4 grouped entry unavailable")
    e, m, n, k = 2, 128, 128, 256
    # Each nibble 0x2 is +1 in E2M1. Unit scales make the exact dot product K.
    w = torch.full((e, n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    raw = torch.full((e, n, k // 32), 127, dtype=torch.uint8, device="cuda")
    ws = dg.preprocess_mxfp4_scales(raw)
    bias = torch.tensor([1.001, -2.0], device="cuda")[:, None].expand(e, n).contiguous()
    shape = (e, m) if masked else (e * m,)
    a = torch.full((*shape, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((*shape, k // 32), 127, dtype=torch.uint8, device="cuda")
    out = torch.empty((*shape, n), dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([m, 1], dtype=torch.int32, device="cuda")
    if masked:
        dg.fp4_m_grouped_gemm_nt_masked((a, scales), (w, ws), bias, out, counts, 64)
    else:
        rows = torch.arange(e, dtype=torch.int32, device="cuda").repeat_interleave(m)
        rows[m + 1 :] = -1
        dg.m_grouped_fp4_gemm_nt_nopad((a, scales), (w, ws), bias, out, rows, counts)
    result = out.view(e, m, n).cpu()
    for i, count in enumerate(counts.tolist()):
        expected = (bias[i].cpu() + k).bfloat16().expand(count, n)
        assert torch.equal(result[i, :count], expected)


@pytest.mark.parametrize("channelwise", [False, True])
def test_fp8_dense(channelwise):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )

    m, n, k = 32, 128, 256
    a = torch.ones(m, k, device="cuda").to(torch.float8_e4m3fn)
    w = torch.ones(n, k, device="cuda").to(torch.float8_e4m3fn)
    if channelwise:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticChannelSym,
        )

        config = ppu.FP8ScaledMMLinearLayerConfig(
            kFp8StaticChannelSym,
            kFp8DynamicTokenSym,
            (k, n),
            torch.bfloat16,
            torch.bfloat16,
        )
        with set_current_vllm_config(VllmConfig()):
            kernel = ppu.PPUCutlassFP8ScaledMMLinearKernel(config, [])
        forward = torch.compile(kernel.apply_scaled_mm, backend="eager", fullgraph=True)
        out = forward(
            A=a,
            B=w.t(),
            As=torch.full((m, 1), 0.5, device="cuda"),
            Bs=torch.full((n, 1), 0.25, device="cuda"),
            out_dtype=torch.bfloat16,
            bias=torch.ones(n, dtype=torch.bfloat16, device="cuda"),
            output_shape=[m, n],
        )
        assert torch.all(out == k / 8 + 1)
    else:
        raw = torch.full((1, 2), 125, dtype=torch.uint8, device="cuda")
        weight = deepgemm_post_process_fp8_weight_block(w, raw, (128, 128), False)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        dg.fp8_gemm_nt((a, torch.full((m, 2), 0.5, device="cuda")), weight, out)
        assert torch.all(out == k / 8)


@pytest.mark.parametrize("lengths", [[[0]], [[0], [0]], [[0], [4], [8], [0]]])
def test_mqa_schedule_on_device(lengths):
    x = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    metadata = dg.get_paged_mqa_logits_metadata(x, 64, dg.get_num_sms())
    assert metadata.is_cuda and metadata.numel() > 0
    assert x.tolist() == lengths
    torch.accelerator.synchronize()


@pytest.mark.parametrize(
    "decode,ends",
    [([2, 2], [10, 7]), ([2, 1], [10, 7]), ([3, 3], [10, 7]), ([2, 2], [0, 0])],
)
@pytest.mark.parametrize("max_len,columns,width", [(128, 2, 2), (1025, 20, 18)])
def test_speculative_mqa_on_device(monkeypatch, decode, ends, max_len, columns, width):
    from vllm.v1.attention.backends.mla import indexer

    monkeypatch.setattr(indexer, "get_total_cp_world_size", lambda: 1)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=max_len),
        attention_config=SimpleNamespace(use_fp4_indexer_cache=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=max(decode) - 1),
    )
    builder = indexer.DeepseekV32IndexerMetadataBuilder(
        SimpleNamespace(block_size=64), [], config, torch.device("cuda")
    )
    assert builder.use_flattening
    seq = torch.tensor(ends, dtype=torch.int32)
    table = torch.arange(2 * columns, dtype=torch.int32).view(2, columns)
    lens = torch.tensor(decode, dtype=torch.int32)
    lengths, blocks, queries, size, pad = builder._prepare_decode_tensors(
        seq.cuda(),
        table.cuda(),
        lens.cuda(),
        lens,
        torch.tensor([0, decode[0]], device="cuda", dtype=torch.int32),
        2,
        sum(decode),
        not builder.use_flattening,
        max(decode),
        max(decode),
    )
    assert size == sum(decode) and not pad and torch.all(queries == 1)
    expected = [
        max(t, 0) for end, n in zip(ends, decode) for t in range(end - n + 1, end + 1)
    ]
    assert lengths.tolist() == expected
    assert torch.equal(blocks.cpu(), table[:, :width].repeat_interleave(lens, dim=0))
    metadata = dg.get_paged_mqa_logits_metadata(lengths[:, None], 64, builder.num_sms)
    assert metadata.shape == builder.scheduler_metadata_buffer.shape
    torch.accelerator.synchronize()
