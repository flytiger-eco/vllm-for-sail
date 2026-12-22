# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility wrapper for DeepGEMM API changes.

Users of vLLM should always import **only** these wrappers.
"""

import ast
import functools
import importlib
import json
import os
from collections.abc import Callable
from enum import Enum
from typing import Any, NoReturn

import torch

import vllm.envs as envs
from vllm.logger import logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_gemm
from vllm.utils.math_utils import cdiv


best_configs = None
MAX_DECODE_BS = 1025
CANDIDATE_Ms = [1, 2, 4, 8] + list(range(16, MAX_DECODE_BS, 16))


@functools.cache
def get_deep_gemm_best_configs():
    if is_v900():
        return None
    config_dir = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "ppu_deepgemm_configs"
    )
    if not os.path.exists(config_dir):
        return None
    configs = os.listdir(config_dir)

    config_dict_in_all = dict()

    device_name = current_platform.get_device_name().replace(" ", "_")
    device_name_signature = f",device_name={device_name}-"
    logger.info_once("ppu deepgemm start loading config......")

    for config in configs:
        if device_name_signature not in config:
            logger.debug_once(f"ppu deepgemm skipping device_name_signature {config}")
            continue
        logger.info_once(f"ppu deepgemm loading device_name_signature {config}")

        config_file_path = os.path.join(config_dir, config)
        config_dict = dict()

        try:
            with open(config_file_path) as f:
                config_dict = json.load(f)
            config_dict = dict(
                [((x["M"], x["N"], x["K"], x["num_groups"]), x) for x in config_dict]
            )
        except FileNotFoundError:
            logger.warning_once(f"Empty config found in {config_file_path}.")

        if config_dict:
            config_dict_in_all.update(config_dict)

    if not config_dict_in_all:
        logger.warning_once("No ppu deep gemm config found")

    return config_dict_in_all


@functools.cache
def get_deep_gemm_config(M, N, K, num_groups):
    best_configs = get_deep_gemm_best_configs()
    if best_configs is not None:
        # find neariest config
        config = None
        if (M, N, K, num_groups) in best_configs:
            config = ast.literal_eval(best_configs[(M, N, K, num_groups)]["config"])
            logger.debug_once("directly hit best config")
        else:

            def find_closest(lst, x):
                # As a dividing line of P and D
                if M > MAX_DECODE_BS:
                    return -1
                else:
                    return min(lst, key=lambda y: abs(y - x))

            candidate_Ms = CANDIDATE_Ms
            M_candidate = find_closest(candidate_Ms, M)
            if (M_candidate, N, K, num_groups) in best_configs:
                config = ast.literal_eval(best_configs[(M_candidate, N, K, num_groups)]["config"])
                logger.debug_once("find closest best config")
        if config is None:
            logger.debug_once(
                f"No config matched for M={M} N={N} K={K} num_groups = {num_groups}"
            )
            return None

        num_sms = config["num_min_sms"]
        block_m = config["best_block_m"]
        block_n = config["best_block_n"]
        block_k = config["block_k"]
        warp_m = config["warp_m"]
        warp_n = config["warp_n"]
        num_stages = config["best_num_stages"]
        smem_config = config["best_smem_config"]
        return (
            num_sms,
            block_m,
            block_n,
            block_k,
            warp_m,
            warp_n,
            num_stages,
            smem_config,
        )
    else:
        return None

class DeepGemmQuantScaleFMT(Enum):
    # Float32 scales in Float32 tensor
    FLOAT32 = 0
    # Compute float32 scales and ceil the scales to UE8M0.
    # Keep the scales in Float32 tensor.
    FLOAT32_CEIL_UE8M0 = 1
    # Compute float32 scales and ceil the scales to UE8M0.
    # Pack the scales into a int32 tensor where each int32
    # element contains 4 scale values.
    UE8M0 = 2

    @classmethod
    def init_oracle_cache(cls) -> None:
        """Initialize the oracle decision and store it in the class cache"""
        cached = getattr(cls, "_oracle_cache", None)
        if cached is not None:
            return

        use_e8m0 = (
            envs.VLLM_USE_DEEP_GEMM_E8M0
            and is_deep_gemm_supported()
            and (_fp8_gemm_nt_impl is not None)
        )
        if not use_e8m0:
            cls._oracle_cache = cls.FLOAT32  # type: ignore
            return

        cls._oracle_cache = (  # type: ignore
            cls.UE8M0
            if current_platform.is_device_capability_family(100)
            else cls.FLOAT32_CEIL_UE8M0
        )

    @classmethod
    def from_oracle(cls) -> "DeepGemmQuantScaleFMT":
        """Return the pre-initialized oracle decision"""
        cached = getattr(cls, "_oracle_cache", None)
        assert cached is not None, "DeepGemmQuantScaleFMT oracle cache not initialized"
        return cached


@functools.cache
def is_deep_gemm_supported() -> bool:
    """Return `True` if DeepGEMM is supported on the current platform.
    Currently, only Hopper and Blackwell GPUs are supported.
    """
    is_supported_arch = current_platform.is_ppu()
    return envs.VLLM_USE_DEEP_GEMM and has_deep_gemm() and is_supported_arch


@functools.cache
def is_deep_gemm_e8m0_used() -> bool:
    """Return `True` if vLLM is configured to use DeepGEMM "
    "E8M0 scale on a Hopper or Blackwell-class GPU.
    """
    logger.info_once(
        "PPU DeepGEMM do not support E8M0", scope="local"
    )
    return False


def _missing(*_: Any, **__: Any) -> NoReturn:
    """Placeholder for unavailable DeepGEMM backend."""
    raise RuntimeError(
        "PPU DeepGEMM backend is not available or outdated. Please install or "
        "update the `deep_gemm` to a newer version."
    )

# Dense and grouped GEMM
_bf16_gemm_nt_impl: Callable[..., Any] | None = None
_fp8_compact = False
_fp8_gemm_nt_impl: Callable[..., Any] | None = None
_fp8_einsum_impl: Callable[..., Any] | None = None
_fp8_grouped_nopad_impl: Callable[..., Any] | None = None
_grouped_masked_impl: Callable[..., Any] | None = None
_int8_gemm_nt_impl: Callable[..., Any] | None = None
_int8_einsum_impl: Callable[..., Any] | None = None
_int8_grouped_nopad_impl: Callable[..., Any] | None = None
_int8_grouped_masked_impl: Callable[..., Any] | None = None
_bf16_grouped_nopad_impl: Callable[..., Any] | None = None
_bf16_grouped_masked_impl: Callable[..., Any] | None = None
_fp4_grouped_nopad_impl: Callable[..., Any] | None = None
_fp4_grouped_masked_impl: Callable[..., Any] | None = None

# mqa logtiss
_fp8_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_paged_mqa_logits_impl: Callable[..., Any] | None = None
_int8_mqa_logits_impl: Callable[..., Any] | None = None
_int8_paged_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_fp4_mqa_logits_impl: Callable[..., Any] | None = None
_fp8_fp4_paged_mqa_logits_impl: Callable[..., Any] | None = None
_get_paged_mqa_logits_metadata_impl: Callable[..., Any] | None = None
_tf32_hc_prenorm_gemm_impl: Callable[..., Any] | None = None

# auxiliary
_get_mn_major_tma_aligned_tensor_impl: Callable[..., Any] | None = None
_get_mk_alignment_for_contiguous_layout_impl: Callable[..., Any] | None = None
_transform_sf_into_required_layout_impl: Callable[..., Any] | None = None
_set_compile_mode_impl: Callable[..., Any] | None = None
_get_compile_mode_impl: Callable[..., Any] | None = None


@functools.cache
def _lazy_init() -> None:
    """Import deep_gemm and resolve symbols on first use."""

    global _fp8_gemm_nt_impl, _fp8_einsum_impl
    global _grouped_masked_impl, _fp8_grouped_nopad_impl
    global _int8_gemm_nt_impl, _int8_einsum_impl
    global _int8_grouped_nopad_impl, _int8_grouped_masked_impl
    global _bf16_grouped_nopad_impl, _bf16_grouped_masked_impl
    global _fp4_grouped_nopad_impl, _fp4_grouped_masked_impl
    global _set_compile_mode_impl, _get_compile_mode_impl
    global _fp8_mqa_logits_impl, _fp8_paged_mqa_logits_impl
    global _int8_mqa_logits_impl, _int8_paged_mqa_logits_impl
    global _fp8_fp4_mqa_logits_impl, _fp8_fp4_paged_mqa_logits_impl
    global _get_paged_mqa_logits_metadata_impl
    global _tf32_hc_prenorm_gemm_impl
    global _get_mn_major_tma_aligned_tensor_impl
    global _get_mk_alignment_for_contiguous_layout_impl
    global _transform_sf_into_required_layout_impl
    global _bf16_gemm_nt_impl, _fp8_compact

    if not has_deep_gemm():
        return

    # Set up deep_gemm cache path
    DEEP_GEMM_JIT_CACHE_ENV_NAME = "DG_JIT_CACHE_DIR"
    if not os.environ.get(DEEP_GEMM_JIT_CACHE_ENV_NAME, None):
        os.environ[DEEP_GEMM_JIT_CACHE_ENV_NAME] = os.path.join(
            envs.VLLM_CACHE_ROOT, "deep_gemm"
        )

    try:
        _dg = importlib.import_module("deep_gemm")
    except (ImportError, OSError) as exc:
        # has_deep_gemm() also sees the bundled NVIDIA package. Its API
        # cannot substitute for the V900 runtime.
        if not is_v900():
            raise
        logger.warning_once("V900 DeepGEMM is unavailable: %s", str(exc))
        return

    _fp8_gemm_nt_impl = getattr(_dg, "gemm_fp8_fp8_bf16_nt", None)
    _fp8_einsum_impl = getattr(_dg, "fp8_einsum", None)
    _fp8_grouped_nopad_impl = getattr(_dg, "m_grouped_gemm_fp8_fp8_bf16_nt_nopad", None)
    _grouped_masked_impl = getattr(_dg, "fp8_m_grouped_gemm_nt_masked", None)
    _fp8_mqa_logits_impl = getattr(_dg, "fp8_mqa_logits", None)
    _fp8_paged_mqa_logits_impl = getattr(_dg, "fp8_paged_mqa_logits", None)
    _int8_mqa_logits_impl = getattr(_dg, "int8_mqa_logits", None)
    _int8_paged_mqa_logits_impl = getattr(_dg, "int8_paged_mqa_logits", None)
    _fp8_fp4_mqa_logits_impl = getattr(_dg, "fp8_fp4_mqa_logits", None)
    _fp8_fp4_paged_mqa_logits_impl = getattr(_dg, "fp8_fp4_paged_mqa_logits", None)
    _get_paged_mqa_logits_metadata_impl = getattr(
        _dg, "get_paged_mqa_logits_metadata", None
    )
    _tf32_hc_prenorm_gemm_impl = getattr(_dg, "tf32_hc_prenorm_gemm", None)
    _get_mn_major_tma_aligned_tensor_impl = getattr(
        _dg, "get_mn_major_tma_aligned_tensor", None
    )
    _get_mk_alignment_for_contiguous_layout_impl = getattr(
        _dg, "get_mk_alignment_for_contiguous_layout", None
    )
    _transform_sf_into_required_layout_impl = getattr(
        _dg, "transform_sf_into_required_layout", None
    )
    _int8_gemm_nt_impl = getattr(_dg, "gemm_int8_int8_bf16_nt", None)
    _int8_einsum_impl = getattr(_dg, "int8_einsum", None)
    _int8_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_int8_int8_bf16_nt_nopad", None
    )
    _int8_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_int8_int8_bf16_nt_masked", None
    )
    _bf16_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_bf16_bf16_bf16_nt_nopad", None
    )
    _bf16_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_bf16_bf16_bf16_nt_masked", None
    )
    _fp4_grouped_nopad_impl = getattr(
        _dg, "m_grouped_gemm_fp4_fp4_bf16_nt_nopad", None
    )
    _fp4_grouped_masked_impl = getattr(
        _dg, "m_grouped_gemm_fp4_fp4_bf16_nt_masked", None
    )
    _get_compile_mode_impl = getattr(_dg, "get_compile_mode", None)
    _set_compile_mode_impl = getattr(_dg, "set_compile_mode", None)
    _bf16_gemm_nt_impl = getattr(_dg, "bf16_gemm_nt", None)
    if is_v900():
        # CUDA-compatible packages export the combined fp8_fp4 API. On newer
        # builds the unprefixed dense/masked aliases can be legacy-only.
        renamed = callable(getattr(_dg, "ppu0017_fp8_gemm_nt", None))
        if renamed:
            _fp8_gemm_nt_impl = _dg.ppu0017_fp8_gemm_nt
            _grouped_masked_impl = getattr(
                _dg, "ppu0017_fp8_m_grouped_gemm_nt_masked", None
            )
            _fp4_grouped_masked_impl = getattr(
                _dg, "ppu0017_m_grouped_fp8_fp4_gemm_nt_masked", None
            )
            _bf16_grouped_masked_impl = getattr(
                _dg, "ppu0017_m_grouped_bf16_gemm_nt_masked", None
            )
        else:
            _fp8_gemm_nt_impl = getattr(_dg, "fp8_fp4_gemm_nt", None) or getattr(
                _dg, "fp8_gemm_nt", None
            )
            _fp4_grouped_masked_impl = getattr(
                _dg, "m_grouped_fp8_fp4_gemm_nt_masked", None
            )
            _grouped_masked_impl = _fp4_grouped_masked_impl or getattr(
                _dg, "fp8_m_grouped_gemm_nt_masked", None
            )
            _bf16_grouped_masked_impl = getattr(
                _dg, "m_grouped_bf16_gemm_nt_masked", None
            )

        _fp4_grouped_nopad_impl = getattr(
            _dg, "m_grouped_fp8_fp4_gemm_nt_contiguous", None
        )
        _fp8_grouped_nopad_impl = _fp4_grouped_nopad_impl
        if not renamed and _fp8_grouped_nopad_impl is None:
            # 2.6 compact FP8 takes raw counts and a host-side expected M.
            _fp8_grouped_nopad_impl = getattr(_dg, "m_grouped_fp8_gemm_nt_nopad", None)
            _fp8_compact = callable(_fp8_grouped_nopad_impl)
        _bf16_grouped_nopad_impl = getattr(
            _dg, "m_grouped_bf16_gemm_nt_contiguous", None
        )
        _int8_grouped_nopad_impl = _int8_grouped_masked_impl = None
    elif _bf16_gemm_nt_impl is None:
        _bf16_gemm_nt_impl = getattr(_dg, "gemm_bf16_bf16_bf16_nt", None)
    DeepGemmQuantScaleFMT.init_oracle_cache()


def supports_grouped_gemm(dtype: str, *, masked: bool) -> bool:
    """Check the entry used by the selected expert and activation layout."""
    if not is_deep_gemm_supported():
        return False
    if not is_v900():
        return True
    _lazy_init()
    if dtype in ("fp8", "mxfp4") and not callable(
        _transform_sf_into_required_layout_impl
    ):
        return False
    entries = {
        "bf16": (_bf16_grouped_nopad_impl, _bf16_grouped_masked_impl),
        "fp8": (_fp8_grouped_nopad_impl, _grouped_masked_impl),
        "mxfp4": (_fp4_grouped_nopad_impl, _fp4_grouped_masked_impl),
    }
    return callable(entries[dtype][int(masked)])


def get_num_sms() -> int:
    _lazy_init()
    _dg = importlib.import_module("deep_gemm")
    return int(_dg.get_num_sms())


@functools.cache
def get_mk_alignment_for_contiguous_layout(
    is_blockwise: bool | None = False,
    is_mxfp4: bool | None = False,
) -> list[int]:
    # ppu bf16 and int8 don't need 128 align
    # ppu mxfp4 need 16 align
    if is_mxfp4:
        block = 16
    elif is_blockwise:
        block = 128
    else:
        block = 1
    if is_v900():
        _lazy_init()
        if not (is_blockwise and not is_mxfp4 and _fp8_compact):
            # M is a scheduler tile size. K is the storage unit (16 packed
            # bytes for MXFP4), independent of M.
            get_alignment = _get_mk_alignment_for_contiguous_layout_impl
            alignment = get_alignment() if callable(get_alignment) else 128
            if (
                type(alignment) is not int
                or alignment <= 0
                or alignment & (alignment - 1)
            ):
                raise ValueError(f"Invalid DeepGEMM M alignment: {alignment}")
            return [alignment, block]
    return [1, block]


def get_col_major_tma_aligned_tensor(x: torch.Tensor) -> torch.Tensor:
    """Wrapper for DeepGEMM's get_mn_major_tma_aligned_tensor"""
    _lazy_init()
    if _get_mn_major_tma_aligned_tensor_impl is None:
        return _missing()
    return _get_mn_major_tma_aligned_tensor_impl(x)


def fp8_gemm_nt(*args, **kwargs):
    _lazy_init()
    if _fp8_gemm_nt_impl is None:
        return _missing(*args, **kwargs)
    if is_v900():
        kwargs.setdefault("disable_ue8m0_cast", True)
    return _fp8_gemm_nt_impl(*args, **kwargs)


def m_grouped_fp8_gemm_nt_nopad(a, b, out, rows, counts=None, **kwargs):
    _lazy_init()
    if _fp8_grouped_nopad_impl is None:
        return _missing()
    if is_v900():
        kwargs.setdefault("disable_ue8m0_cast", True)
        if _fp8_compact:
            groups = b[0].shape[0]
            if (
                groups == 0
                or counts is None
                or counts.shape != (groups,)
                or counts.dtype != torch.int32
                or counts.device != out.device
                or a[0].shape[0] != out.shape[0]
            ):
                raise ValueError("Compact FP8 requires matching rows and int32 counts")
            if out.shape[0] == 0:
                return
            a = (a[0], a[1].contiguous())
            # Compact rows have alignment 1. Use capacity as a host-side
            # scheduling hint, never synchronize to read device counts.
            expected_m = cdiv(out.shape[0], groups)
            return _fp8_grouped_nopad_impl(a, b, out, counts, expected_m, **kwargs)
        return _fp8_grouped_nopad_impl(a, b, out, rows, **kwargs)
    if counts is None:
        return _fp8_grouped_nopad_impl(a, b, out, rows, **kwargs)
    return _fp8_grouped_nopad_impl(a, b, out, rows, counts, **kwargs)


def fp8_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    if is_v900():
        kwargs.setdefault("disable_ue8m0_cast", True)
    return _grouped_masked_impl(*args, **kwargs)


def supports_int8_dense() -> bool:
    _lazy_init()
    return callable(_int8_gemm_nt_impl)


def int8_gemm_nt(*args, **kwargs):
    _lazy_init()
    if _int8_gemm_nt_impl is None:
        return _missing(*args, **kwargs)
    if is_v900() and kwargs.get("configs") is None:
        kwargs.pop("configs", None)
    return _int8_gemm_nt_impl(*args, **kwargs)


def bf16_gemm_nt(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor):
    _lazy_init()
    if _bf16_gemm_nt_impl is None:
        return _missing()
    return _bf16_gemm_nt_impl(_tma_aligned(a), _tma_aligned(b), out)


@functools.cache
def is_v900() -> bool:
    return current_platform.is_v900()


def bf16_dense_deepgemm_enabled() -> bool:
    """Whether unquantized BF16 dense GEMMs may run on DeepGEMM.

    ``VLLM_PPU_DENSE_BACKEND`` is the same selector the FP8 dense kernels use:
    ``deepgemm`` forces the backend on, any other explicit value opts out. When
    it is unset, V900 defaults to DeepGEMM while PPU 1.5 stays opt-in.
    """
    dense_backend = envs.VLLM_PPU_DENSE_BACKEND
    if dense_backend and dense_backend != "deepgemm":
        return False
    return is_v900() or (
        current_platform.is_ppu()
        and current_platform.is_device_capability(89)
        and dense_backend == "deepgemm"
    )


def bf16_dense_deepgemm_available() -> bool:
    if not bf16_dense_deepgemm_enabled():
        return False
    if not is_deep_gemm_supported():
        return False
    _lazy_init()
    return callable(_bf16_gemm_nt_impl)


def bf16_dense_deepgemm_weight_ok(weight: torch.Tensor) -> bool:
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    if weight.shape[0] <= 0 or weight.shape[1] <= 0:
        return False
    if not (weight.is_cuda and weight.is_contiguous()):
        return False
    if current_platform.is_device_capability(89):
        # The 1.5 NT kernel tiles N in pairs and rejects an odd N at JIT time.
        return weight.shape[0] % 2 == 0
    return True


# DeepGEMM's TMA descriptors require a 16-byte-aligned base address; an
# unaligned operand surfaces as a bare driver error instead of a clean raise.
_TMA_ADDR_ALIGNMENT_BYTES = 16


def _tma_aligned(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.data_ptr() % _TMA_ADDR_ALIGNMENT_BYTES == 0:
        return tensor
    return tensor.clone()


def bf16_dense_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16 dense linear via DeepGEMM's NT kernel (K-major operands only).

    The layer selects eligible weights before graph capture.
    """
    original_shape = x.shape
    x_2d = x.reshape(-1, original_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, n = x_2d.shape[0], weight.shape[0]
    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m != 0:
        bf16_gemm_nt(x_2d, weight, output)
    if bias is not None:
        output = output + bias
    return output.view(*original_shape[:-1], n)


def fp8_einsum(*args, **kwargs):
    _lazy_init()
    if _fp8_einsum_impl is None:
        return _missing(*args, **kwargs)
    return _fp8_einsum_impl(*args, **kwargs)


def int8_einsum(*args, **kwargs):
    _lazy_init()
    if _int8_einsum_impl is None:
        return _missing(*args, **kwargs)
    return _int8_einsum_impl(*args, **kwargs)

def m_grouped_int8_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if _int8_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    return _int8_grouped_nopad_impl(*args, **kwargs)


def int8_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _int8_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _int8_grouped_masked_impl(*args, **kwargs)


def m_grouped_bf16_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if _bf16_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    if is_v900():
        return _bf16_grouped_nopad_impl(*args[:4], **kwargs)
    return _bf16_grouped_nopad_impl(*args, **kwargs)


def preprocess_mxfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Convert checkpoint E8M0 weights once, before graph capture."""
    _lazy_init()
    if not is_v900():
        return importlib.import_module("deep_gemm").preprocess_mxfp4_scales(scales)

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        _upcast_e8m0_to_fp32,
    )

    if not callable(_transform_sf_into_required_layout_impl):
        raise RuntimeError("V900 MXFP4 requires transform_sf_into_required_layout")
    sf = _upcast_e8m0_to_fp32(scales.contiguous())
    groups, n, blocks = sf.shape
    return transform_sf_into_required_layout(
        sf, n, blocks * 32, (1, 32), num_groups=groups
    )


def _v900_grouped_fp4(impl, a, b, bias, out, rows, expected_m=None, **kwargs):
    # The CUDA API tags two packed E2M1 values as int8 and packs FP32
    # granularity-32 scales internally. Counts only belong to the masked API.
    a_scale = a[1]
    if a_scale.dtype in (torch.uint8, torch.uint16):
        # DeepEP low-latency dispatch supplies E8M0 bytes or pairs
        # directly, bypassing downcast_to_mxfp4.
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            _upcast_e8m0_to_fp32,
        )

        a_scale = _upcast_e8m0_to_fp32(a_scale.contiguous().view(torch.uint8))
    a = (a[0].view(torch.int8), a_scale)
    b = (b[0].view(torch.int8), b[1])
    kwargs.setdefault("disable_ue8m0_cast", False)
    kwargs.setdefault("recipe_a", (1, 32))
    kwargs.setdefault("recipe_b", (1, 32))
    if expected_m is None:
        impl(a, b, out, rows, **kwargs)
        if bias is not None and bias.numel():
            # Keep FP32 bias until the final store. Padding is not expert 0.
            selected = bias[rows.clamp_min(0)]
            selected.masked_fill_(rows[:, None] < 0, 0)
            out.add_(selected)
    else:
        impl(a, b, out, rows, expected_m, **kwargs)
        if bias is not None and bias.numel():
            out.add_(bias.unsqueeze(1))


def m_grouped_fp4_gemm_nt_nopad(*args, **kwargs):
    _lazy_init()
    if _fp4_grouped_nopad_impl is None:
        return _missing(*args, **kwargs)
    if is_v900():
        return _v900_grouped_fp4(_fp4_grouped_nopad_impl, *args[:5], **kwargs)
    return _fp4_grouped_nopad_impl(*args, **kwargs)


def fp4_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _fp4_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    if is_v900():
        return _v900_grouped_fp4(_fp4_grouped_masked_impl, *args, **kwargs)
    return _fp4_grouped_masked_impl(*args, **kwargs)


def bf16_m_grouped_gemm_nt_masked(*args, **kwargs):
    _lazy_init()
    if _bf16_grouped_masked_impl is None:
        return _missing(*args, **kwargs)
    return _bf16_grouped_masked_impl(*args, **kwargs)


def transform_sf_into_required_layout(*args, **kwargs):
    _lazy_init()
    if _transform_sf_into_required_layout_impl is None:
        return _missing(*args, **kwargs)
    return _transform_sf_into_required_layout_impl(*args, **kwargs)


def fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N])
            with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.
        clean_logits: Whether to clean the unfilled logits into `-inf`.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    _lazy_init()
    if _fp8_mqa_logits_impl is None:
        return _missing()
    return _fp8_mqa_logits_impl(
        q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=clean_logits
    )


def int8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute INT8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.int8` by caller.
        kv: Tuple `(k_int8, k_scales)` where `k_int8` has shape [N, D] with
            dtype `torch.int8` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    _lazy_init()
    if _int8_mqa_logits_impl is None:
        return _missing()
    return _int8_mqa_logits_impl(
        q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=clean_logits
    )


def fp8_fp4_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool,
    logits_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute MQA logits for a single sequence without KV paging.

    Unified FP8/FP4 dispatch — the underlying DeepGEMM kernel takes
    ``q = (values, scales_or_None)`` where ``scales`` is None for FP8 Q
    (per-token scale is folded into ``weights``) and a packed block-scale
    tensor for MXFP4 Q.

    Args:
        q: Tuple ``(q_values, q_scale)``. FP8 path: q_values is [M, H, D]
            float8_e4m3fn and q_scale is None (per-token scale is folded
            into ``weights``). FP4 path: q_values is packed uint8 and
            q_scale is the companion block-scale tensor.
        kv: Tuple `(k_packed, k_scales)` — FP8 layout is [N, D]
            float8_e4m3fn plus fp32 scales [N]; FP4 layout is packed uint8.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query
            position, shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query
            position, shape [M], dtype int32.
        clean_logits: Whether to clean the unfilled logits into `-inf`.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    _lazy_init()
    if _fp8_fp4_mqa_logits_impl is None:
        return _missing()
    if logits_dtype is None:
        logits_dtype = torch.float32
    return _fp8_fp4_mqa_logits_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=clean_logits,
        logits_dtype=logits_dtype,
    )


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_size: int,
    num_sms: int,
    metadata_extra: tuple | None = None,
) -> torch.Tensor:
    """Build scheduling metadata for paged MQA logits.

    Args:
        context_lens: Tensor of shape [B], dtype int32; effective context length
            per batch element.
        block_size: KV-cache block size in tokens (e.g., 64).
        num_sms: Number of SMs available. 132 for Hopper

    Returns:
        Backend-specific tensor consumed by `fp8_paged_mqa_logits` to
        schedule work across SMs.
    """
    _lazy_init()
    if _get_paged_mqa_logits_metadata_impl is None:
        return _missing()
    if is_v900():
        # V900 uses the three-argument scheduler. Only scheduling sees
        # the dummy four-token group; never mutate the actual decode lengths.
        if context_lens.numel() == 0:
            raise ValueError("V900 MQA scheduling requires a nonempty batch")
        lengths = context_lens.clone()
        lengths[:1].masked_fill_(~context_lens.any(), 4)
        return _get_paged_mqa_logits_metadata_impl(lengths, block_size, num_sms)
    kwargs = {}
    if metadata_extra is not None:
        kwargs["metadata_extra"] = metadata_extra
    return _get_paged_mqa_logits_metadata_impl(
        context_lens, block_size, num_sms, **kwargs,
    )


def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute FP8 MQA logits using paged KV-cache.

    Args:
        q_fp8: Query tensor of shape [B, next_n, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv_cache_fp8: Paged KV-cache in packed FP8+scale layout with shape
            [num_blocks, block_size, 1, D+4], dtype `torch.uint8`. The last
            4 bytes per (block,pos) store the `float` dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B], dtype int32; effective context length
            for each batch element.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        schedule_metadata: Returned by `get_paged_mqa_logits_metadata`;
            used to distribute work across SMs.
        max_model_len: Maximum sequence length used to size the logits output.
        clean_logits: Whether to clean the unfilled logits into `-inf`.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    _lazy_init()
    if _fp8_paged_mqa_logits_impl is None:
        return _missing()
    return _fp8_paged_mqa_logits_impl(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
    )


def int8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
) -> torch.Tensor:
    """Compute INT8 MQA logits using paged KV-cache.

    Args:
        q_fp8: Query tensor of shape [B, next_n, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv_cache_fp8: Paged KV-cache in packed FP8+scale layout with shape
            [num_blocks, block_size, 1, D+4], dtype `torch.uint8`. The last
            4 bytes per (block,pos) store the `float` dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B], dtype int32; effective context length
            for each batch element.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        schedule_metadata: Returned by `get_paged_mqa_logits_metadata`;
            used to distribute work across SMs.
        max_model_len: Maximum sequence length used to size the logits output.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    _lazy_init()
    if _int8_paged_mqa_logits_impl is None:
        return _missing()
    return _int8_paged_mqa_logits_impl(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
    )


def fp8_fp4_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    clean_logits: bool,
    logits_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute MQA logits using a paged KV-cache.

    Unified FP8/FP4 dispatch — the underlying DeepGEMM kernel takes
    ``q = (values, scales_or_None)``; pass ``(q_tensor, None)`` for the FP8
    path and ``(q_values, q_scale)`` for MXFP4.

    Args:
        q: Tuple ``(q_values, q_scale)``. FP8 path: q_values is
            [B, next_n, H, D] float8_e4m3fn and q_scale is None. FP4 path:
            q_values is packed uint8 and q_scale is the companion
            block-scale tensor.
        kv_cache: Paged KV-cache. FP8 layout is [num_blocks, block_size, 1,
            D+4], dtype `torch.uint8`, with the last 4 bytes per (block, pos)
            storing the float dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B], dtype int32; effective context length
            for each batch element.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        schedule_metadata: Returned by `get_paged_mqa_logits_metadata`;
            used to distribute work across SMs.
        max_model_len: Maximum sequence length used to size the logits output.
        clean_logits: Whether to clean the unfilled logits into `-inf`.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    _lazy_init()
    if _fp8_fp4_paged_mqa_logits_impl is None:
        return _missing()
    if logits_dtype is None:
        logits_dtype = torch.float32
    return _fp8_fp4_paged_mqa_logits_impl(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=clean_logits,
        logits_dtype=logits_dtype,
    )


def tf32_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_split: int,
) -> torch.Tensor:
    """
    Perform the following computation:
        out = x.float() @ fn.T
        sqrsum = x.float().square().sum(-1)

    See the caller function for shape requirement
    """
    _lazy_init()
    if _tf32_hc_prenorm_gemm_impl is None:
        return _missing()
    return _tf32_hc_prenorm_gemm_impl(
        x,
        fn,
        out,
        sqrsum,
        num_split,
    )


def _has_compile_mode() -> bool:
    return callable(_get_compile_mode_impl) and callable(_set_compile_mode_impl)


def get_compile_mode(*args, **kwargs):
    _lazy_init()
    if is_v900() and not _has_compile_mode():
        return None
    if _get_compile_mode_impl is None:
        return _missing(*args, **kwargs)
    return _get_compile_mode_impl(*args, **kwargs)


def set_compile_mode(*args, **kwargs):
    _lazy_init()
    if is_v900() and not _has_compile_mode():
        return None
    if _set_compile_mode_impl is None:
        return _missing(*args, **kwargs)
    return _set_compile_mode_impl(*args, **kwargs)


def _ceil_to_ue8m0(x: torch.Tensor):
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def _align(x: int, y: int) -> int:
    return cdiv(x, y) * y


# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/v2.1.1/csrc/utils/math.hpp#L19
def get_tma_aligned_size(x: int, element_size: int) -> int:
    return _align(x, 16 // element_size)


DEFAULT_BLOCK_SIZE = [128, 128]


# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/dd6ed14acbc7445dcef224248a77ab4d22b5f240/deep_gemm/utils/math.py#L38
@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: list[int] = DEFAULT_BLOCK_SIZE, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = current_platform.fp8_dtype()
    assert x.dim() == 2
    m, n = x.shape
    block_m, block_n = block_size
    x_padded = torch.zeros(
        (_align(m, block_m), _align(n, block_n)), dtype=x.dtype, device=x.device
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, block_m, x_padded.size(1) // block_n, block_n)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    _, fp8_max = get_fp8_min_max()
    sf = x_amax / fp8_max
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(fp8_dtype)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(
        x_view.size(0), x_view.size(2)
    )


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    """Return a global difference metric for unit tests.

    DeepGEMM kernels on Blackwell/B200 currently exhibit noticeable per-element
    error, causing `torch.testing.assert_close` to fail.  Instead of checking
    every element, we compute a cosine-style similarity over the whole tensor
    and report `1 - sim`.  Once kernel accuracy improves this helper can be
    removed.
    """

    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def should_use_deepgemm_for_fp8_linear(
    output_dtype: torch.dtype,
    weight_shape: tuple[int, int],
    supports_deep_gemm: bool | None = None,
):
    if (envs.VLLM_PPU_DENSE_BACKEND
        and envs.VLLM_PPU_DENSE_BACKEND != "deepgemm"):
        return False

    if is_v900():
        _lazy_init()
        if not (
            callable(_fp8_gemm_nt_impl)
            and callable(_transform_sf_into_required_layout_impl)
        ):
            return False
    if supports_deep_gemm is None:
        supports_deep_gemm = is_deep_gemm_supported()

    # Verify DeepGEMM N/K dims requirements
    # NOTE: Also synchronized with test_w8a8_block_fp8_deep_gemm_matmul
    # test inside kernels/quantization/test_block_fp8.py
    N_MULTIPLE = 64
    K_MULTIPLE = 128

    return (
        supports_deep_gemm
        and output_dtype == torch.bfloat16
        and weight_shape[0] % N_MULTIPLE == 0
        and weight_shape[1] % K_MULTIPLE == 0
    )


def fp8_mqa_logits_torch(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging (CUDA fallback).

    This is a pure PyTorch fallback for CUDA when DeepGEMM is not available.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.
    """
    kv_fp8, scale = kv
    seq_len_kv = kv_fp8.shape[0]
    k = kv_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)

    mask_lo = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    logits = logits.masked_fill(~mask, float("-inf"))

    return logits


def fp8_paged_mqa_logits_torch(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Compute FP8 MQA logits using paged KV-cache (CUDA fallback).

    This is a pure PyTorch fallback for CUDA when DeepGEMM is not available.
    Handles head_dim = 132 (128 + 4 for RoPE).

    Args:
        q: Query tensor of shape [B, next_n, H, D].
        kv_cache: Paged KV-cache in packed FP8+scale layout with shape
            [num_blocks, block_size, 1, D+4], dtype `torch.uint8`. The last
            4 bytes per (block,pos) store the `float` dequant scale.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B], dtype int32; effective context length
            for each batch element.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        max_model_len: Maximum sequence length used to size the logits output.

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.
    """
    fp8_dtype = current_platform.fp8_dtype()
    batch_size, next_n, heads, dim = q.size()
    kv_cache, scale = kv_cache[..., :dim], kv_cache[..., dim:]
    scale = scale.contiguous().view(torch.float)
    q = q.float()
    kv_cache = kv_cache.view(fp8_dtype).float() * scale
    num_blocks, block_size, _, dim = kv_cache.size()
    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    for i in range(batch_size):
        context_len = context_lens[i].item()
        q_offsets = torch.arange(context_len - next_n, context_len, device=q.device)
        weight_slice = (
            weights[i * next_n : (i + 1) * next_n, :].transpose(0, 1).contiguous()
        )
        for block_idx in range(cdiv(context_len, block_size)):
            block_id = block_tables[i][block_idx]
            qx, kx = q[i], kv_cache[block_id]
            k_offsets = torch.arange(
                block_idx * block_size, (block_idx + 1) * block_size, device=q.device
            )
            mask = (k_offsets[None, :] < context_len) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            s = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            logits[
                i * next_n : (i + 1) * next_n,
                block_idx * block_size : (block_idx + 1) * block_size,
            ] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float("-inf"))
    return logits


__all__ = [
    "calc_diff",
    "DeepGemmQuantScaleFMT",
    "fp8_gemm_nt",
    "fp8_einsum",
    "m_grouped_fp8_gemm_nt_nopad",
    "fp8_m_grouped_gemm_nt_masked",
    "int8_gemm_nt",
    "m_grouped_int8_gemm_nt_nopad",
    "int8_m_grouped_gemm_nt_masked",
    "is_v900",
    "supports_grouped_gemm",
    "supports_int8_dense",
    "bf16_gemm_nt",
    "bf16_dense_linear",
    "bf16_dense_deepgemm_available",
    "bf16_dense_deepgemm_weight_ok",
    "preprocess_mxfp4_scales",
    "m_grouped_bf16_gemm_nt_nopad",
    "bf16_m_grouped_gemm_nt_masked",
    "m_grouped_fp4_gemm_nt_nopad",
    "fp4_m_grouped_gemm_nt_masked",
    "fp8_mqa_logits",
    "fp8_mqa_logits_torch",
    "fp8_paged_mqa_logits",
    "fp8_paged_mqa_logits_torch",
    "int8_mqa_logits",
    "int8_paged_mqa_logits",
    "fp8_fp4_mqa_logits",
    "fp8_fp4_paged_mqa_logits",
    "get_paged_mqa_logits_metadata",
    "per_block_cast_to_fp8",
    "is_deep_gemm_e8m0_used",
    "is_deep_gemm_supported",
    "get_num_sms",
    "should_use_deepgemm_for_fp8_linear",
    "get_col_major_tma_aligned_tensor",
    "get_mk_alignment_for_contiguous_layout",
]
