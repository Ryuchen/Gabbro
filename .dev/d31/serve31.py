"""Loopback-only test server using the project's own Qwen4 model view."""

import argparse
import json
import os
import sys
from unittest.mock import patch

from qsa28 import D, dispatch, extension, mx


def main(args):
    if mx.device_info()["device_name"] != "Apple M1 Max":
        raise RuntimeError("This experimental profile targets Apple M1 Max.")
    base = D / "d31/runtime"
    os.environ["OMLX_BASE_PATH"] = str(base)
    from gemm31 import install_gemm, preload

    if args.mode in ("gemm", "all"):
        preload()
    fast = extension()

    from cost31 import control
    from dynamic31 import vocab
    from prefill import VIEW, checkpoint

    from omlx.cli import main as serve
    from omlx.model_settings import ModelSettingsManager
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )
    from omlx.settings import GlobalSettings

    checkpoint(VIEW)
    apply_mlx_vlm_qwen4_exp_compat_patch()
    cfg = GlobalSettings.load(base_path=base)
    cfg.server.host = "127.0.0.1"
    cfg.server.port = args.port
    cfg.model.model_dirs = [str(VIEW.parent)]
    cfg.scheduler.max_concurrent_requests = 1
    cfg.scheduler.concurrent_priority = "prefill"
    cfg.scheduler.prefill_priority = "speed"
    cfg.cache.enabled = False
    cfg.save()
    settings = ModelSettingsManager(base)
    model = settings.get_settings(VIEW.name)
    model.activation_fp16_enabled = True
    model.mtp_enabled = True
    model.mtp_fixed_depth = None
    model.mtp_adaptive_max_depth = 3
    model.qwen4_ple_ssd_offload = True
    model.trust_remote_code = True
    settings.set_settings(VIEW.name, model)
    original = GlobalSettings.to_scheduler_config

    def configure(self):
        plan = original(self)
        plan.prefill_step_size = 8192
        return plan

    sys.argv = [
        "omlx",
        "serve",
        "--base-path",
        str(base),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--headless",
    ]
    with (
        dispatch(fast, 72) as hits,
        control(args.mode) as counts,
        install_gemm((31, 31) if args.mode in ("gemm", "all") else None) as gh,
        vocab(
            "reuse" if args.mode in ("reuse", "combo", "all") else "base"
        ) as head_stats,
        patch.object(GlobalSettings, "to_scheduler_config", configure),
    ):
        run = fast.sparse_gqa_attention
        seen = False

        def direct(*a, **kw):
            nonlocal seen
            y = run(*a, **kw)
            if hits:
                if not seen:
                    print("D31 direct QSA active", flush=True)
                seen = True
                hits.clear()
            return y

        with patch.object(fast, "sparse_gqa_attention", direct):
            print("D31 local Qwen4", args.mode, args.port, flush=True)
            try:
                return serve()
            finally:
                print("D31 kernels", json.dumps(counts), flush=True)
                print("D31 subset", json.dumps(head_stats), flush=True)
                print("D31 gemm", json.dumps(gh), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("base", "reuse", "cost", "combo", "gemm", "all"),
        default="base",
    )
    parser.add_argument("--port", type=int, default=18091)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Invalid port")
    raise SystemExit(main(args))
