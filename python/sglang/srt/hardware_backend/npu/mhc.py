# SPDX-License-Identifier: Apache-2.0
"""Ascend pre-mix bindings for DeepSeek V4.1 hyper-connections."""

from collections.abc import Callable
from functools import lru_cache

import torch


def _default_mhc_pre_impl() -> str:
    """Select an implementation for the active SDK, including 9.3.0 beta builds."""
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        version = detect_cann_version()
    except (ImportError, OSError, RuntimeError, ValueError):
        # Older SDK detectors cannot parse release qualifiers in version.cfg.
        build = getattr(torch.version, "cann", None) or ""
        return (
            "cann_recipes_infer_cann930"
            if build.partition("-")[0] == "9.3.0"
            else "auto"
        )

    if version.partition("-")[0] == "9.3.0":
        return "cann_recipes_infer_cann930"
    if version.startswith("9.2."):
        return "cann_recipes_infer_cann920"
    return "torch_native"


@lru_cache(maxsize=1)
def resolve_premix(override: str | None) -> Callable:
    """Bind the mHC pre-mix calling convention once per worker configuration."""
    impl = override or _default_mhc_pre_impl()
    if impl == "cann_recipes_infer_cann930":
        from sgl_kernel_npu._third_party.sgl_cann_recipes_infer import npu_hc_pre_v2

        def cann930(hc, x, previous_pre):
            cfg = hc.cfg
            y, post, comb, pre = npu_hc_pre_v2(
                x,
                hc.fn,
                hc.scale,
                hc.base,
                previous_pre,
                hc_mult=cfg.mult,
                hc_sinkhorn_iters=cfg.sinkhorn_iters,
                hc_eps=cfg.eps,
                norm_eps=cfg.rms_eps,
            )
            return y.to(x.dtype), post, comb, pre

        return cann930

    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    def registered(hc, x, previous_pre):
        cfg = hc.cfg
        return mhc_pre_dpskv4(
            x,
            hc.fn,
            hc.scale,
            hc.base,
            cfg.mult,
            cfg.sinkhorn_iters,
            cfg.eps,
            cfg.rms_eps,
            pre_mix=previous_pre,
            return_pre=True,
            impl=impl,
        )

    return registered
