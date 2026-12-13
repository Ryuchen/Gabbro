"""Start the isolated, single-request Qwen4 development server on loopback."""

import argparse
import os
import sys

from prefill import ROOT, VIEW, D, checkpoint

from omlx.cli import main
from omlx.model_settings import ModelSettingsManager
from omlx.patches import qwen35_moe_routed_decode as routed
from omlx.settings import GlobalSettings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mtp", choices=["auto", "auto2", "code", "prose", "2"], default="auto"
)
parser.add_argument(
    "--resident",
    action="store_true",
    help="Keep PLE in RAM. Requires about 12 GiB extra.",
)
parser.add_argument(
    "--router",
    choices=["stock", "split"],
    default="stock",
    help="Run the FP16 router top-k separately from the expert gate/up kernel.",
)
parser.add_argument(
    "--ane",
    choices=["int8", "int8-a8", "mixed", "fp16"],
    help="Single ANE on 18082. int8 uses W8 for both GDN branches. int8-a8 also quantizes shared activations. mixed retains the original GPU widths.",
)
parser.add_argument(
    "--ane-trace",
    action="store_true",
    help="Report native phase counters for each request",
)
parser.add_argument("--prepare", action="store_true")
args = parser.parse_args()
checkpoint(VIEW)
if args.ane_trace and not args.ane:
    parser.error("--ane-trace requires --ane")
base = D / ("m1max-ane" if args.ane else "m1max")
port = 18082 if args.ane else 18080
os.environ["OMLX_BASE_PATH"] = str(base)
settings = GlobalSettings.load(base_path=base)
settings.server.host = "127.0.0.1"
settings.server.port = port
settings.model.model_dirs = [str(VIEW.parent)]
settings.scheduler.max_concurrent_requests = 1
settings.scheduler.concurrent_priority = "prefill"
settings.scheduler.prefill_priority = "speed"
settings.cache.enabled = False
settings.save()
manager = ModelSettingsManager(base)
model = manager.get_settings(VIEW.name)
model.activation_fp16_enabled = True
model.mtp_enabled = True
model.mtp_fixed_depth = {"code": 3, "prose": 1, "2": 2}.get(args.mtp)
model.mtp_adaptive_max_depth = {"auto": 3, "auto2": 2}.get(args.mtp)
model.qwen4_ple_ssd_offload = not args.resident
model.trust_remote_code = True
if args.ane:
    from d11 import hybrid

    for key, value in hybrid.settings(2048, args.ane).items():
        setattr(model, key, value)
    hybrid.install_server(args.ane, VIEW, args.ane_trace)
manager.set_settings(VIEW.name, model)
if args.prepare:
    print("Prepared", base, VIEW.name, "MTP", args.mtp)
    raise SystemExit(0)
argv = [
    "omlx",
    "serve",
    "--base-path",
    str(base),
    "--host",
    "127.0.0.1",
    "--port",
    str(port),
    "--headless",
]
if args.router == "stock" and not args.ane:
    os.execv(str(ROOT / ".venv/bin/omlx"), argv)

if args.router == "split":
    routed._TOPK_FOLD_MAX_ROWS = 0
    print("Project Qwen4 profile: separate router top-k, MTP", args.mtp, flush=True)
sys.argv = argv
raise SystemExit(main())
