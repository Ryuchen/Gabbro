#!/bin/sh
set -eu
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_qwen35_moe_routed_decode.py tests/test_qwen35_moe_verify_window.py tests/test_qwen35_moe_router.py >.dev/logs/d5focused.log 2>&1 || { tail -14 .dev/logs/d5focused.log |cut -c1-144;exit 1; }
tail -2 .dev/logs/d5focused.log
.dev/run env PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 python -u .dev/d5/final.py final --profiles code_python novel_en --variants new-1 base-1 new-2 base-2 new-auto base-auto --reps 4 --checks 1 --quality new-1 base-1 >.dev/logs/d5final.log 2>&1 || { tail -12 .dev/logs/d5final.log|cut -c1-143;exit 1; }
tail -4 .dev/logs/d5final.log|cut -c1-143
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q >.dev/logs/d5suite.log 2>&1 || tail -2 .dev/logs/d5suite.log
