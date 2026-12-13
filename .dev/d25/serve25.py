"""Loopback-only test server using the project's own Qwen4 model view."""

import argparse
import os
import sys
from contextlib import nullcontext
from unittest.mock import patch

from install23 import install
from micro23 import D, mx, use_extension


def main(args):
    if mx.device_info()["device_name"] != "Apple M1 Max":
        raise RuntimeError("This experimental profile targets Apple M1 Max.")
    base = D / "d25/runtime"
    os.environ["OMLX_BASE_PATH"] = str(base)
    fast = use_extension()
    from control import PairedDepth
    from prefill import VIEW, checkpoint
    from strategy import bg, depth_strategy

    from omlx.cli import main as serve
    from omlx.model_settings import ModelSettingsManager
    from omlx.settings import GlobalSettings

    checkpoint(VIEW)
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
    model.mtp_fixed_depth = 2 if args.mode == "fixed" else None
    model.mtp_adaptive_max_depth = {"auto": 3, "boost": 3, "paired": 2}.get(args.mode)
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
        install(fast) as hits,
        depth_strategy(args.mode == "boost"),
        patch.object(bg, "_DepthController", PairedDepth)
        if args.mode == "paired"
        else nullcontext(),
        patch.object(GlobalSettings, "to_scheduler_config", configure),
    ):
        run = fast.sparse_gqa_attention
        seen = False

        def direct(*a, **kw):
            nonlocal seen
            y = run(*a, **kw)
            if hits:
                if not seen:
                    print("D25 direct QSA active", flush=True)
                seen = True
                hits.clear()
            return y

        with patch.object(fast, "sparse_gqa_attention", direct):
            print("D25 local Qwen4", args.mode, args.port, flush=True)
            return serve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("auto", "boost", "fixed", "paired"), default="auto"
    )
    parser.add_argument("--port", type=int, default=18085)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Invalid port")
    raise SystemExit(main(args))
