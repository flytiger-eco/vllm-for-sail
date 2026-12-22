# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Warmup deep_gemm kernels.
DeepGEMM JIT's the kernels. The warmup aims to JIT all the kernels that would
be used during model execution beforehand.
"""

import math
import time

import torch
from tqdm import tqdm

import vllm.envs as envs
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_node_count,
    get_world_group,
    is_global_first_rank,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.ppu_deep_gemm_moe import (
    PPUDeepGemmExperts,
    PPUDeepGemmExpertsMXFP4,
)
from vllm.model_executor.layers.fused_moe.experts.ppu_batched_deep_gemm_moe import (
    PPUBatchedDeepGemmExpertsMXFP4,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import compute_aligned_M
from vllm.model_executor.layers.fused_moe.layer import FusedMoE, FusedMoEModularMethod
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.tracing import instrument
from vllm.utils.ppu_deep_gemm import (
    bf16_gemm_nt,
    is_v900,
    fp8_gemm_nt,
    get_compile_mode,
    get_deep_gemm_config,
    get_mk_alignment_for_contiguous_layout,
    int8_gemm_nt,
    m_grouped_bf16_gemm_nt_nopad,
    m_grouped_fp8_gemm_nt_nopad,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_int8_gemm_nt_nopad,
    fp4_m_grouped_gemm_nt_masked,
    set_compile_mode,
)
from vllm.utils.import_utils import has_deep_gemm
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)


_LOCAL_RANK_INFO: tuple[int, int] | None = None


def _get_local_rank_and_size() -> tuple[int, int]:
    global _LOCAL_RANK_INFO
    if _LOCAL_RANK_INFO is not None:
        return _LOCAL_RANK_INFO
    try:
        world = get_world_group()
        local_rank = world.local_rank
        # NOTE: assume even node layout
        node_count = get_node_count()
        if node_count > 0 and world.world_size % node_count == 0:
            _LOCAL_RANK_INFO = (local_rank, world.world_size // node_count)
    except Exception:
        _LOCAL_RANK_INFO = (0, 1)
    return _LOCAL_RANK_INFO


def _shard_m_values_chunked(m_values: list[int]) -> list[int]:
    rank, world_size = _get_local_rank_and_size()
    if world_size <= 1 or not m_values:
        return m_values
    # A V900 grouped warmup can have fewer aligned M values than ranks.
    chunk = (
        cdiv(len(m_values), world_size)
        if is_v900()
        else len(m_values) // world_size
    )
    start = rank * chunk
    end = min(len(m_values), start + chunk)
    return m_values[start:end]


# PPU NOTE: need align with ppu deep gemm if on PPU
def _generate_optimal_warmup_m_values(
    max_tokens: int, n: int, device: torch.device
) -> list[int]:
    """
    Generate M values that cover all possible DeepGEMM kernel configurations.
    Reference: https://github.com/deepseek-ai/DeepGEMM/blob/79f48ee15a82dd5fad5cd9beaa393c1f755e6b55/csrc/jit_kernels/heuristics/common.hpp

    Args:
        max_tokens: Maximum number of tokens to warmup for
        n: The actual N dimension from the weight tensor
        device: The torch device to get properties from.
    """

    # DeepGEMM's possible block sizes
    block_ms = [64, 128, 256]
    block_ns = list(range(16, min(257, n + 1), 16))
    num_sms = num_compute_units(device.index)

    m_values = set()

    # Always include small cases
    m_values.update([1, 2, 4] + [i for i in range(8, 65, 8)])

    # Collect M values where different wave patterns occur
    for block_m in block_ms:
        for block_n in block_ns:
            if block_n > n:
                continue

            # Add key M boundaries for this block combination
            for wave in range(1, 11):  # Up to 10 waves
                # M where this block config transitions to next wave
                target_blocks = wave * num_sms
                m = target_blocks * block_m // cdiv(n, block_n)
                if 1 <= m <= max_tokens:
                    m_values.add(m)

            # Add block_m boundaries
            for multiple in range(1, max_tokens // block_m + 1):
                m = multiple * block_m
                if m <= max_tokens:
                    m_values.add(m)

    return sorted(m_values)


def _extract_data_from_linear_base_module(
    m: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """
    Extract weights, weight scales and quantization block sizes from the given
    LinearBase module.
    """
    assert isinstance(m, LinearBase)
    if isinstance(m.quant_method, Fp8LinearMethod):
        assert m.quant_method.block_quant
        assert m.quant_method.quant_config is not None

        w = m.weight
        ws = m.weight_scale_inv if hasattr(m, "weight_scale_inv") else m.weight_scale
        quant_block_size = m.quant_method.quant_config.weight_block_size

        assert isinstance(w, torch.Tensor)
        assert isinstance(ws, torch.Tensor)
        assert quant_block_size is not None
        return (w, ws, quant_block_size)
    elif isinstance(m.quant_method, CompressedTensorsLinearMethod):
        w = m.weight
        ws = m.weight_scale_inv if hasattr(m, "weight_scale_inv") else m.weight_scale
        assert isinstance(w, torch.Tensor)
        assert isinstance(ws, torch.Tensor)
        quant_block_size = 1
        return (w, ws, quant_block_size)
    else:
        raise RuntimeError("Unsupported quant_method for current platform")


def _extract_data_from_fused_moe_module(
    m: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Extract weights, weight scales and num_topk from FusedMoE module.
    """
    assert isinstance(m, FusedMoE)
    w13 = m.w13_weight
    w2 = m.w2_weight
    if w13.dtype in [torch.bfloat16, torch.float16]:
        assert isinstance(w13, torch.Tensor)
        assert isinstance(w2, torch.Tensor)
        w13_s = None
        w2_s = None
    elif w13.dtype in [torch.int8, torch.uint8, torch.float8_e4m3fn]:
        w13_s = (
            m.w13_weight_scale_inv
            if hasattr(m, "w13_weight_scale_inv")
            else m.w13_weight_scale
        )
        w2_s = (
            m.w2_weight_scale_inv
            if hasattr(m, "w2_weight_scale_inv")
            else m.w2_weight_scale
        )

        assert isinstance(w13, torch.Tensor)
        assert isinstance(w13_s, torch.Tensor)
        assert isinstance(w2, torch.Tensor)
        assert isinstance(w2_s, torch.Tensor)
    else:
        raise RuntimeError

    num_topk = m.top_k
    return w13, w13_s, w2, w2_s, num_topk


def _fp8_linear_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    """
    Return True if the input module/layer could be processed with DeepGEMM.
    """
    if envs.VLLM_PPU_DENSE_BACKEND and envs.VLLM_PPU_DENSE_BACKEND != "deepgemm":
        return False

    # FIXME: this logic is brittle and incorrect - since we
    # could use DeepGEMM with for than just Fp8LinearMethod
    if not (
        isinstance(module, LinearBase)
        and isinstance(module.quant_method, Fp8LinearMethod)
        and module.quant_method.block_quant
        and not module.quant_method.use_marlin
    ):
        return False

    if is_v900():
        from vllm.model_executor.kernels.linear.scaled_mm.ppu import (
            PPUDeepGemmFp8BlockScaledMMKernel,
        )

        return isinstance(
            module.quant_method.fp8_linear, PPUDeepGemmFp8BlockScaledMMKernel
        )

    block_size = get_mk_alignment_for_contiguous_layout()[0]
    w, _, block_sizes = _extract_data_from_linear_base_module(module)

    block_sizes_valid = (
        block_sizes[1] == get_mk_alignment_for_contiguous_layout()[1]
    )

    return (
        block_sizes_valid
        and w.ndim == 2
        and w.shape[0] % block_size == 0
        and w.shape[1] % block_size == 0
    )


def _selected_experts(module: torch.nn.Module):
    kernel = getattr(module.quant_method, "moe_kernel", None)
    return getattr(kernel, "fused_experts", None)


def _fused_moe_grouped_gemm_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    if envs.VLLM_PPU_MOE_BACKEND and envs.VLLM_PPU_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, FusedMoE):
        return False
    if is_v900():
        experts = _selected_experts(module)
        return (
            isinstance(experts, PPUDeepGemmExperts)
            and experts.quant_config.use_fp8_w8a8
        )

    moe_quant_config = module.quant_method.get_fused_moe_quant_config(module)

    if (
        moe_quant_config is None
        or moe_quant_config.quant_dtype != torch.float8_e4m3fn
        or (
            moe_quant_config.block_shape
            and moe_quant_config.block_shape[1]
            != get_mk_alignment_for_contiguous_layout()[1]
        )
    ):
        return False

    if not isinstance(module.quant_method, FusedMoEModularMethod):
        # modular kernels could invoke deep_gemm_moe_fp8
        return True

    # Further check if the ModularKernel implementation uses the DeepGemmExperts
    return isinstance(
        module.quant_method.moe_kernel, (PPUDeepGemmExperts)
    )


FP8_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _get_gemm_nt_m_values(w: torch.Tensor, max_tokens: int) -> list[int]:
    """Get the M values to warmup for a given weight tensor."""
    n, _ = w.size()
    device = w.device

    # Use optimal M values only if VLLM_DEEP_GEMM_WARMUP is set to "relax".
    # Otherwise warmup all token sizes to avoid JIT compilation in hotpath
    if envs.VLLM_DEEP_GEMM_WARMUP == "relax":
        return _generate_optimal_warmup_m_values(max_tokens, n, device)
    else:
        assert envs.VLLM_DEEP_GEMM_WARMUP == "full", (
            "Expected "
            'VLLM_DEEP_GEMM_WARMUP env to be set to "full" but got '
            f"{envs.VLLM_DEEP_GEMM_WARMUP}"
        )
        return list(range(1, max_tokens + 1))


def _deepgemm_fp8_gemm_nt_warmup(
    w: torch.Tensor,
    ws: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in FP8_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()
    _, block_k = get_mk_alignment_for_contiguous_layout(is_blockwise=is_v900())

    device = w.device
    a1q = torch.empty((max_tokens, k), device=device, dtype=torch.float8_e4m3fn)
    a1q_scales = torch.empty(
        (max_tokens, k // block_k), device=device, dtype=torch.float32
    )
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        fp8_gemm_nt(
            (a1q[:num_tokens], a1q_scales[:num_tokens]), (w, ws), out[:num_tokens]
        )
        if pbar is not None:
            pbar.update(1)

    FP8_GEMM_NT_WARMUP_CACHE.add(w.size())


GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _get_grouped_gemm_params(
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_topk: int,
    max_tokens: int,
) -> tuple[int, int, torch.Tensor, int]:
    assert w1.size(0) == w2.size(0), "w1 and w2 must have the same number of experts"

    block_m, block_k = get_mk_alignment_for_contiguous_layout(
        is_blockwise=is_v900() and w1.dtype == torch.float8_e4m3fn,
        is_mxfp4=is_v900() and w1.dtype == torch.uint8,
    )
    num_experts = w1.size(0)
    device = w1.device

    # Assumes all ranks have the same max_num_batched_tokens
    max_tokens = get_dp_group().world_size * max_tokens

    # This is the maximum GroupedGemm M size that we expect to run
    # the grouped_gemm with.
    MAX_M = compute_aligned_M(
        max_tokens, num_topk, num_experts, block_m, expert_tokens_meta=None
    )
    # Distribute expert-ids evenly.
    MAX_BLOCKS = MAX_M // block_m
    expert_ids_block = torch.randint(
        low=0, high=num_experts, size=(MAX_BLOCKS,), device=device, dtype=torch.int32
    )
    expert_ids = torch.repeat_interleave(expert_ids_block, block_m, dim=0)

    return MAX_M, block_m, expert_ids, block_k


def _grouped_fp8_m_values(max_m: int, block_m: int, experts: int) -> list[int]:
    if envs.VLLM_DEEP_GEMM_WARMUP != "relax" or block_m != 1 or not is_v900():
        return list(range(block_m, max_m + 1, block_m))
    # Compact dispatch selects kernels by ceil(rows / experts). Map the
    # boundaries in that space back to row counts for the actual warmup.
    values = {1, max_m}
    for tile in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        values.update(m * experts for m in (tile - 1, tile, tile + 1))
    return sorted(m for m in values if 0 < m <= max_m)


def _deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, block_k = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        _, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.float8_e4m3fn)
        if block_k == 1:
            # channel-wise
            a1q_scales = torch.empty((MAX_M, 1), device=device, dtype=torch.float32)
        else:
            # block-wise
            a1q_scales = torch.empty(
                (MAX_M, k // block_k), device=device, dtype=torch.float32
            )
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = _grouped_fp8_m_values(MAX_M, block_m, w.size(0))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            counts = None
            if is_v900() and block_m == 1:
                # Compact GEMM reads counts instead of the padded row map.
                per_expert, extra = divmod(num_tokens, w.size(0))
                counts = torch.full(
                    (w.size(0),), per_expert, device=device, dtype=torch.int32
                )
                counts[:extra].add_(1)
            m_grouped_fp8_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
                counts,
            )

            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_fp8_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [m for m in model.modules() if _fp8_linear_may_use_deep_gemm(m)]

    for dgm in dg_modules:
        w, ws, _ = _extract_data_from_linear_base_module(dgm)
        _deepgemm_fp8_gemm_nt_warmup(w=w, ws=ws, max_tokens=max_tokens, pbar=pbar)


def deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm(m)
    ]

    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _int8_linear_may_use_deep_gemm(module: torch.nn.Module) -> bool:
    """
    Return True if the input module/layer could be processed with DeepGEMM.
    """
    if envs.VLLM_PPU_DENSE_BACKEND and envs.VLLM_PPU_DENSE_BACKEND != "deepgemm":
        return False

    if not (
        isinstance(module, LinearBase)
        and isinstance(module.quant_method, CompressedTensorsLinearMethod)
        and getattr(module.quant_method.quantization_config, "quant_format", None) == "int-quantized"
    ):
        return False

    if is_v900():
        kernel = getattr(getattr(module, "scheme", None), "kernel", None)
        return getattr(kernel, "use_deepgemm_int8_gemm", False)
    w, _, _ = _extract_data_from_linear_base_module(module)

    return (
        has_deep_gemm()
        and w.ndim == 2
    )


def _fused_moe_grouped_gemm_may_use_deep_gemm_int8(module: torch.nn.Module) -> bool:
    if is_v900():
        return False
    if envs.VLLM_PPU_MOE_BACKEND and envs.VLLM_PPU_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, FusedMoE):
        return False

    moe_quant_config = module.quant_method.get_fused_moe_quant_config(module)

    if moe_quant_config is None or moe_quant_config.quant_dtype != torch.int8:
        return False

    if not isinstance(module.quant_method, FusedMoEModularMethod):
        # modular kernels could invoke deep_gemm_moe_int8
        return True

    mk: FusedMoEKernel = module.quant_method.moe_kernel
    # Further check if the ModularKernel implementation uses the DeepGemmExperts
    return isinstance(mk.fused_experts, (PPUDeepGemmExperts))


INT8_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_int8_gemm_nt_warmup(
    w: torch.Tensor,
    ws: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in INT8_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()
    scale_cols = 1 if is_v900() else k // get_mk_alignment_for_contiguous_layout()[0]

    device = w.device
    a1q = torch.empty((max_tokens, k), device=device, dtype=torch.int8)
    a1q_scales = torch.empty(
        (max_tokens, scale_cols), device=device, dtype=torch.float32
    )
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        int8_gemm_nt(
            (a1q[:num_tokens], a1q_scales[:num_tokens]), (w, ws), out[:num_tokens]
        )
        if pbar is not None:
            pbar.update(1)

    INT8_GEMM_NT_WARMUP_CACHE.add(w.size())


GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        e, n, k = w.size()
        # int8 w8a8 deepgemm use int8 input with per-token quant sacle
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.int8)
        a1q_scales = torch.empty((MAX_M, 1), device=device, dtype=torch.float32)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            best_config = get_deep_gemm_config(num_tokens, n, k, num_groups=e)
            m_grouped_int8_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                out[:num_tokens],
                expert_ids[:num_tokens],
                None,
                best_config,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_int8_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [m for m in model.modules() if _int8_linear_may_use_deep_gemm(m)]

    for dgm in dg_modules:
        w, ws, _ = _extract_data_from_linear_base_module(dgm)
        _deepgemm_int8_gemm_nt_warmup(w=w, ws=ws, max_tokens=max_tokens, pbar=pbar)


def deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_int8(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_int8_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(module: torch.nn.Module) -> bool:
    if envs.VLLM_PPU_MOE_BACKEND and envs.VLLM_PPU_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, FusedMoE):
        return False

    moe_quant_config = module.quant_method.get_fused_moe_quant_config(module)

    if is_v900():
        experts = _selected_experts(module)
        return (
            isinstance(experts, PPUDeepGemmExperts)
            and experts.quant_config.quant_dtype is None
            and module.w13_weight.dtype == torch.bfloat16
        )

    if moe_quant_config is None or moe_quant_config.quant_dtype not in [
        torch.bfloat16,
        torch.float16,
        None,
    ]:
        return False

    # Note: ref vllm/model_executor/layers/fused_moe/config.py
    # moe_quant_config.quant_dtype means unquantized or is already quantized.
    # quant dtype return _a1.dtype. So we need more check here for wna16.
    if (
        moe_quant_config is None
        or moe_quant_config.use_int8_w8a16
        or moe_quant_config.use_int4_w4a16
        or moe_quant_config.use_fp8_w8a16
        or moe_quant_config.use_nvfp4_w4a16
        or moe_quant_config.use_mxfp4_w4a16
    ):
        return False

    if not isinstance(module.quant_method, FusedMoEModularMethod):
        # modular kernels could invoke deep_gemm_moe_bf16
        return True

    mk: FusedMoEKernel = module.quant_method.moe_kernel
    # Further check if the ModularKernel implementation uses the DeepGemmExperts
    return isinstance(mk.fused_experts, (PPUDeepGemmExperts))


GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        _, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.bfloat16)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        # Generate M values in block_m increments (already optimized for MoE)
        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            m_grouped_bf16_gemm_nt_nopad(
                a1q[:num_tokens], w, out[:num_tokens], expert_ids[:num_tokens]
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE: set[torch.Size] = set()


def _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(module: torch.nn.Module) -> bool:
    if is_v900():
        return isinstance(module, FusedMoE) and isinstance(
            _selected_experts(module), PPUDeepGemmExpertsMXFP4
        )
    if envs.VLLM_PPU_MOE_BACKEND and envs.VLLM_PPU_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, FusedMoE):
        return False

    moe_quant_config = module.quant_method.get_fused_moe_quant_config(module)

    if moe_quant_config is None or moe_quant_config.quant_dtype != "mxfp4":
        return False

    if not isinstance(module.quant_method, FusedMoEModularMethod):
        # modular kernels could invoke deep_gemm_moe_fp4
        return True

    mk: FusedMoEKernel = module.quant_method.moe_kernel
    # Only the TP (contiguous / nopad) class — batched (masked) handled
    # separately by _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked.
    return isinstance(mk.fused_experts, PPUDeepGemmExpertsMXFP4)


def _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(
    module: torch.nn.Module,
) -> bool:
    """Return True when the module will use the masked fp4 GEMM (EP path)."""
    if is_v900():
        return isinstance(module, FusedMoE) and isinstance(
            _selected_experts(module), PPUBatchedDeepGemmExpertsMXFP4
        )
    if envs.VLLM_PPU_MOE_BACKEND and envs.VLLM_PPU_MOE_BACKEND != "deepgemm":
        return False

    if not isinstance(module, FusedMoE):
        return False

    moe_quant_config = module.quant_method.get_fused_moe_quant_config(module)

    if moe_quant_config is None or moe_quant_config.quant_dtype != "mxfp4":
        return False

    if not isinstance(module.quant_method, FusedMoEModularMethod):
        return False

    mk: FusedMoEKernel = module.quant_method.moe_kernel
    return isinstance(mk.fused_experts, PPUBatchedDeepGemmExpertsMXFP4)


def _deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if (
        w1.size() in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
        and w2.size() in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    ):
        return

    MAX_M, block_m, expert_ids, _ = _get_grouped_gemm_params(
        w1, w2, num_topk, max_tokens
    )
    device = w1.device

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        num_groups, n, k = w.size()
        a1q = torch.empty((MAX_M, k), device=device, dtype=torch.uint8)
        scale_dtype = torch.float32 if is_v900() else torch.uint8
        a1q_scales = torch.ones((MAX_M, k // 16), device=device, dtype=scale_dtype)
        bias = torch.zeros((num_groups, n), device=device, dtype=torch.float32)
        out = torch.empty((MAX_M, n), device=device, dtype=torch.bfloat16)

        m_values = list(range(block_m, MAX_M + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for num_tokens in m_values:
            m_grouped_fp4_gemm_nt_nopad(
                (a1q[:num_tokens], a1q_scales[:num_tokens]),
                (w, w_scale),
                None if is_v900() else bias[:num_tokens],
                out[:num_tokens],
                expert_ids[:num_tokens],
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules() if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(m)
    ]

    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_grouped_fp4_gemm_nt_masked_warmup(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    num_topk: int,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    """Warm up the masked fp4 grouped GEMM kernel (EP / BatchedExperts path).

    Unlike the nopad (contiguous) variant, the masked kernel takes a 3-D
    weight tensor ``(E, N, K//2)`` and a per-expert token-count array, so we
    construct a ``(E, T, K//2)`` activation tensor and iterate over a range
    of ``expected_m`` values.
    """
    if (
        w1.size() in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE
        and w2.size() in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE
    ):
        return

    num_experts, n1, k_packed = w1.size()  # k_packed = K // 2 (mxfp4)
    device = w1.device

    # Maximum per-expert token count used during real execution
    dp_world = get_dp_group().world_size
    max_tokens_total = dp_world * max_tokens
    max_tokens_per_expert = max(
        1,
        (max_tokens_total * num_topk + num_experts - 1) // num_experts,
    )

    # The masked kernel takes expected_m, not the contiguous row alignment.
    block_m = 16 if is_v900() else get_mk_alignment_for_contiguous_layout()[0]
    # Round up to block_m granularity
    max_tokens_per_expert = math.ceil(max_tokens_per_expert / block_m) * block_m
    max_tokens_per_expert = max(max_tokens_per_expert, block_m)

    def _warmup(w: torch.Tensor, w_scale: torch.Tensor):
        num_groups, n, k_p = w.size()
        scale_dtype = torch.float32 if is_v900() else torch.uint8
        MXFP4_BLOCK = 32
        a = torch.empty(
            (num_groups, max_tokens_per_expert, k_p),
            device=device, dtype=torch.uint8,
        )
        a_scale = torch.ones(
            (num_groups, max_tokens_per_expert, k_p * 2 // MXFP4_BLOCK),
            device=device, dtype=scale_dtype,
        )

        bias = torch.zeros((num_groups, n), device=device, dtype=torch.float32)
        out = torch.empty(
            (num_groups, max_tokens_per_expert, n),
            device=device, dtype=torch.bfloat16,
        )
        # expert_num_tokens: (E,) – uniform load for warmup
        m_values = list(range(block_m, max_tokens_per_expert + 1, block_m))
        m_values = _shard_m_values_chunked(m_values)

        for expected_m in m_values:
            expert_num_tokens = torch.full(
                (num_groups,), expected_m,
                device=device, dtype=torch.int32,
            )
            fp4_m_grouped_gemm_nt_masked(
                (a, a_scale),
                (w, w_scale),
                None if is_v900() else bias,
                out,
                expert_num_tokens,
                expected_m,
            )
            if pbar is not None:
                pbar.update(1)

    for w, ws in [(w1, w1_scale), (w2, w2_scale)]:
        if w.size() not in GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE:
            _warmup(w, ws)
            GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE.add(w.size())


def deepgemm_grouped_fp4_gemm_nt_masked_warmup(
    model: torch.nn.Module, max_tokens: int, pbar: tqdm | None = None
):
    dg_modules = [
        m for m in model.modules()
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(m)
    ]
    for dgm in dg_modules:
        w13, w13_scale, w2, w2_scale, num_topk = _extract_data_from_fused_moe_module(
            dgm
        )
        _deepgemm_grouped_fp4_gemm_nt_masked_warmup(
            w13, w2, w13_scale, w2_scale, num_topk, max_tokens, pbar=pbar
        )


def _count_warmup_iterations(model: torch.nn.Module, max_tokens: int) -> int:
    seen_fp8_sizes: set[torch.Size] = set(FP8_GEMM_NT_WARMUP_CACHE)
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_FP8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fp8_linear_may_use_deep_gemm(m):
            w, _, _ = _extract_data_from_linear_base_module(m)
            if w.size() not in seen_fp8_sizes:
                total += len(_get_gemm_nt_m_values(w, max_tokens))
                seen_fp8_sizes.add(w.size())
        elif _fused_moe_grouped_gemm_may_use_deep_gemm(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            for weight in (w13, w2):
                if weight.size() not in seen_grouped_sizes:
                    total += len(_grouped_fp8_m_values(MAX_M, block_m, weight.size(0)))
                    seen_grouped_sizes.add(weight.size())
    return total


def _count_warmup_iterations_int8(model: torch.nn.Module, max_tokens: int) -> int:
    seen_int8_sizes: set[torch.Size] = set(INT8_GEMM_NT_WARMUP_CACHE)
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _int8_linear_may_use_deep_gemm(m):
            w, _, _ = _extract_data_from_linear_base_module(m)
            if w.size() not in seen_int8_sizes:
                total += len(_get_gemm_nt_m_values(w, max_tokens))
                seen_int8_sizes.add(w.size())
        elif _fused_moe_grouped_gemm_may_use_deep_gemm_int8(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_bf16(model: torch.nn.Module, max_tokens: int) -> int:
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_BF16_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_bf16(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_fp4(model: torch.nn.Module, max_tokens: int) -> int:
    seen_grouped_sizes: set[torch.Size] = set(
        GROUPED_FP4_GEMM_NT_CONTIGUOUS_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_grouped_sizes and w2.size() in seen_grouped_sizes:
                continue
            MAX_M, block_m, _, _ = _get_grouped_gemm_params(
                w13, w2, num_topk, max_tokens
            )
            n_values = (MAX_M - block_m) // block_m + 1
            if w13.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w13.size())
            if w2.size() not in seen_grouped_sizes:
                total += n_values
                seen_grouped_sizes.add(w2.size())
    return total


def _count_warmup_iterations_fp4_masked(model: torch.nn.Module, max_tokens: int) -> int:
    seen_masked_sizes: set[torch.Size] = set(
        GROUPED_FP4_GEMM_NT_MASKED_WARMUP_CACHE
    )

    total = 0
    for m in model.modules():
        if _fused_moe_grouped_gemm_may_use_deep_gemm_fp4_masked(m):
            w13, _, w2, _, num_topk = _extract_data_from_fused_moe_module(m)
            if w13.size() in seen_masked_sizes and w2.size() in seen_masked_sizes:
                continue
            block_m = 16 if is_v900() else get_mk_alignment_for_contiguous_layout()[0]
            num_experts = w13.size(0)
            dp_world = get_dp_group().world_size
            max_tokens_total = dp_world * max_tokens
            max_tpe = math.ceil(
                max(1, (max_tokens_total * num_topk + num_experts - 1) // num_experts)
                / block_m
            ) * block_m
            n_values = max_tpe // block_m
            if w13.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w13.size())
            if w2.size() not in seen_masked_sizes:
                total += n_values
                seen_masked_sizes.add(w2.size())
    return total


BF16_DENSE_GEMM_NT_WARMUP_CACHE: set[torch.Size] = set()


def _deepgemm_bf16_dense_gemm_nt_warmup(
    w: torch.Tensor,
    max_tokens: int,
    pbar: tqdm | None = None,
):
    if w.size() in BF16_DENSE_GEMM_NT_WARMUP_CACHE:
        return

    n, k = w.size()
    device = w.device
    a = torch.empty((max_tokens, k), device=device, dtype=torch.bfloat16)
    out = torch.empty((max_tokens, n), device=device, dtype=torch.bfloat16)

    m_values = _get_gemm_nt_m_values(w, max_tokens)
    m_values = _shard_m_values_chunked(m_values)

    for num_tokens in m_values:
        bf16_gemm_nt(a[:num_tokens], w, out[:num_tokens])
        if pbar is not None:
            pbar.update(1)

    BF16_DENSE_GEMM_NT_WARMUP_CACHE.add(w.size())


def deepgemm_bf16_dense_gemm_nt_warmup(
    model: torch.nn.Module, max_tokens: int
):
    """JIT the BF16 NT GEMM for every linear routed to DeepGEMM.

    ``_ppu_bf16_deepgemm`` is set by ``select_ppu_unquantized_gemm`` in
    ``process_weights_after_loading``, so the routed set is already final here.
    """
    from vllm.utils.ppu_deep_gemm import bf16_dense_deepgemm_available

    if not bf16_dense_deepgemm_available():
        return

    weights: dict[torch.Size, torch.Tensor] = {}
    for module in model.modules():
        if not getattr(module, "_ppu_bf16_deepgemm", False):
            continue
        weight = getattr(module, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and weight.dim() == 2
            and weight.size() not in BF16_DENSE_GEMM_NT_WARMUP_CACHE
        ):
            weights.setdefault(weight.size(), weight)

    if not weights:
        return

    total = sum(
        len(_shard_m_values_chunked(_get_gemm_nt_m_values(w, max_tokens)))
        for w in weights.values()
    )
    start = time.time()
    if is_global_first_rank():
        with tqdm(total=total, desc="DeepGEMM BF16 dense warmup") as pbar:
            for w in weights.values():
                _deepgemm_bf16_dense_gemm_nt_warmup(w, max_tokens, pbar)
    else:
        for w in weights.values():
            _deepgemm_bf16_dense_gemm_nt_warmup(w, max_tokens, None)
    logger.info(
        "DeepGEMM BF16 dense warmup elapsed time: %.6fs", time.time() - start
    )


@instrument(span_name="DeepGemm warmup")
def deep_gemm_warmup(model: torch.nn.Module, max_tokens: int):
    total = _count_warmup_iterations(model, max_tokens)
    total_int8 = _count_warmup_iterations_int8(model, max_tokens)
    total_bf16 = _count_warmup_iterations_bf16(model, max_tokens)
    total_fp4 = (
        _count_warmup_iterations_fp4(model, max_tokens)
        + _count_warmup_iterations_fp4_masked(model, max_tokens)
    )
    if total == 0 and total_int8 == 0 and total_bf16 == 0 and total_fp4 == 0:
        return

    start = time.time()
    old_compile_mode = get_compile_mode()
    set_compile_mode(1)

    # Only show progress bar on rank 0 to avoid cluttered output
    if is_global_first_rank():
        with tqdm(total=total, desc="DeepGEMM warmup") as pbar:
            if total:
                deepgemm_fp8_gemm_nt_warmup(model, max_tokens, pbar)
                deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_int8:
                deepgemm_int8_gemm_nt_warmup(model, max_tokens, pbar)
                deepgemm_grouped_int8_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_bf16:
                deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
            if total_fp4:
                deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(model, max_tokens, pbar)
                deepgemm_grouped_fp4_gemm_nt_masked_warmup(model, max_tokens, pbar)

    else:
        if total:
            deepgemm_fp8_gemm_nt_warmup(model, max_tokens, None)
            deepgemm_grouped_fp8_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_int8:
            deepgemm_int8_gemm_nt_warmup(model, max_tokens, None)
            deepgemm_grouped_int8_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_bf16:
            deepgemm_grouped_bf16_gemm_nt_contiguous_warmup(model, max_tokens, None)
        if total_fp4:
            deepgemm_grouped_fp4_gemm_nt_contiguous_warmup(model, max_tokens, None)
            deepgemm_grouped_fp4_gemm_nt_masked_warmup(model, max_tokens, None)
    set_compile_mode(old_compile_mode)
    elapsed = time.time() - start
    logger.info(f"DeepGemm warmup elapsed time: {elapsed:.6f}s")  # noqa
