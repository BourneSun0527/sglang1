"""Load the Ascend implementation of the optional DeepGEMM package."""

import importlib
from functools import cache


@cache
def load_deep_gemm():
    """Resolve DeepGEMM-Ascend once, before NPU graph capture.

    The CUDA and Ascend distributions both import as ``deep_gemm``. Check the
    NPU architecture API before allowing the extension to consume NPU tensors.
    """
    try:
        importlib.import_module("torch_npu")
        module = importlib.import_module("deep_gemm")
    except ImportError as exc:
        raise RuntimeError(
            "P03 requires DeepGEMM-Ascend and torch_npu; install the Ascend "
            "distribution of deep_gemm before enabling this optimization."
        ) from exc
    required = ("get_npu_arch", "set_npu_arch", "bf16_gemm_nt")
    if any(not callable(getattr(module, name, None)) for name in required):
        raise RuntimeError(
            "P03 requires DeepGEMM-Ascend; the imported deep_gemm lacks its "
            "NPU architecture / BF16 GEMM API. The CUDA package is incompatible."
        )
    return module
