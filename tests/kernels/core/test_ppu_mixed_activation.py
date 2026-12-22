# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise scalar and packed activation launches from the installed PPU wheel."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_ppu(), reason="requires PPU")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [127, 128])
def test_mixed_activations(dtype, width):
    gen = torch.Generator().manual_seed(112)
    x = torch.randn(7, 2 * width, generator=gen).to(dtype)
    inputs = x.cuda()
    gate, up = x.float().chunk(2, dim=-1)
    g = gate.clamp(max=1.5)
    s = x.float()[:, ::2].clamp(max=1.5)
    u = x.float()[:, 1::2].clamp(-1.5, 1.5)
    cases = [
        ("silu_and_mul", (), F.silu(gate) * up),
        ("mul_and_silu", (), gate * F.silu(up)),
        (
            "silu_and_mul_with_clamp",
            (1.5, 1.25, 0.25),
            g * torch.sigmoid(g * 1.25) * (up.clamp(-1.5, 1.5) + 0.25),
        ),
        ("gelu_and_mul", (), F.gelu(gate) * up),
        ("gelu_tanh_and_mul", (), F.gelu(gate, approximate="tanh") * up),
        ("fatrelu_and_mul", (0.25,), F.threshold(gate, 0.25, 0.0) * up),
        ("swigluoai_and_mul", (1.25, 1.5), s * torch.sigmoid(s * 1.25) * (u + 1)),
        ("gelu_new", (), F.gelu(gate, approximate="tanh")),
        ("gelu_fast", (), F.gelu(gate, approximate="tanh")),
        ("gelu_quick", (), gate * torch.sigmoid(1.702 * gate)),
    ]
    tol = {torch.float32: 2e-5, torch.float16: 0.003, torch.bfloat16: 0.02}[dtype]
    for name, args, ref in cases:
        src = inputs if "mul" in name else inputs[:, :width].contiguous()
        out = torch.full_like(gate, float("nan"), dtype=dtype, device="cuda")
        getattr(torch.ops._C, name)(out, src, *args)
        torch.testing.assert_close(
            out.float().cpu(),
            ref,
            atol=tol,
            rtol=tol,
            msg=lambda m, op=name: f"{op}: {m}",
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_silu_quant(dtype):
    if not current_platform.is_device_capability(90):
        pytest.skip("FP8 quantization launch covered on V900")
    x = torch.ones(7, 256, dtype=dtype, device="cuda")
    scale = torch.full((1,), 0.5, device="cuda")
    out = torch.empty(7, 128, dtype=torch.float8_e4m3fn, device="cuda")
    torch.ops._C.silu_and_mul_quant(out, x, scale)
    expected = (F.silu(torch.ones(7, 128)) / 0.5).to(out.dtype)
    assert torch.equal(out.float().cpu(), expected.float())
