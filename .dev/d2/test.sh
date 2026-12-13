#!/bin/sh
set -u
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_row_exact_qmv.py tests/test_qwen35_moe_routed_decode.py tests/test_qwen35_moe_verify_window.py tests/test_qwen35_moe_router.py > .dev/logs/d2focused.log 2>&1 || { tail -12 .dev/logs/d2focused.log;exit 1; }
tail -2 .dev/logs/d2focused.log
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q > .dev/logs/d2suite.log 2>&1
tail -2 .dev/logs/d2suite.log
