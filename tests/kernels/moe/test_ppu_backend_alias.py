# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.oracle import fp8, int8


@pytest.mark.parametrize("ppu", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_explicit_deep_gemm(monkeypatch, ppu, batched):
    """Map only on PPU and preserve the batched expert layout."""
    config = SimpleNamespace(
        moe_backend="deep_gemm",
        has_bias=False,
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=batched),
    )
    monkeypatch.setattr(fp8, "current_platform", SimpleNamespace(is_ppu=lambda: ppu))
    monkeypatch.setattr(fp8, "_get_priority_backends", lambda *_: [])
    supported = SimpleNamespace(is_supported_config=lambda *_: (True, None))
    monkeypatch.setattr(fp8, "backend_to_kernel_cls", lambda _: [supported])
    backend, _ = fp8.select_fp8_moe_backend(config, None, None)
    if batched:
        expected = (
            fp8.Fp8MoeBackend.BATCHED_PPU_DEEPGEMM
            if ppu
            else fp8.Fp8MoeBackend.BATCHED_DEEPGEMM
        )
    else:
        expected = fp8.Fp8MoeBackend.PPU_DEEPGEMM if ppu else fp8.Fp8MoeBackend.DEEPGEMM
    assert backend == expected


def test_int8_deep_gemm_alias(monkeypatch):
    monkeypatch.setattr(int8, "current_platform", SimpleNamespace(is_ppu=lambda: True))
    assert int8.map_int8_backend("deep_gemm") == int8.Int8MoeBackend.PPU_DEEPGEMM
    monkeypatch.setattr(int8, "current_platform", SimpleNamespace(is_ppu=lambda: False))
    with pytest.raises(ValueError, match="not supported"):
        int8.map_int8_backend("deep_gemm")


@pytest.mark.parametrize("oracle", [fp8, int8])
@pytest.mark.parametrize("backend", ["deep_gemm", "ppu_deep_gemm"])
@pytest.mark.parametrize("batched", [False, True])
def test_explicit_ppu_deep_gemm_rejects_bias(monkeypatch, oracle, backend, batched):
    config = SimpleNamespace(
        moe_backend=backend,
        has_bias=True,
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=batched),
    )
    monkeypatch.setattr(
        oracle, "current_platform", SimpleNamespace(is_ppu=lambda: True)
    )
    monkeypatch.setattr(oracle, "_get_priority_backends", lambda *_: [])
    select = (
        fp8.select_fp8_moe_backend if oracle is fp8 else int8.select_int8_moe_backend
    )
    with pytest.raises(ValueError, match="expert bias"):
        select(config, None, None)


def test_auto_skips_biased_ppu_deep_gemm(monkeypatch):
    config = SimpleNamespace(
        moe_backend="auto",
        has_bias=True,
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    monkeypatch.setattr(fp8, "current_platform", SimpleNamespace(is_v900=lambda: True))
    monkeypatch.setattr(fp8.envs, "VLLM_USE_DEEP_GEMM", True)
    monkeypatch.setattr(fp8.envs, "VLLM_MOE_USE_DEEP_GEMM", True)
    monkeypatch.setattr(fp8.envs, "VLLM_PPU_MOE_BACKEND", "deepgemm")

    def candidates(backend):
        assert backend == fp8.Fp8MoeBackend.TRITON
        return [SimpleNamespace(is_supported_config=lambda *_: (True, None))]

    monkeypatch.setattr(fp8, "backend_to_kernel_cls", candidates)
    backend, _ = fp8.select_fp8_moe_backend(config, None, None)
    assert backend == fp8.Fp8MoeBackend.TRITON
