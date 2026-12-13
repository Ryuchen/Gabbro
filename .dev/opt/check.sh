#!/bin/sh
set -u
.dev/run python -u .dev/opt/shadow.py >.dev/logs/opt-shadow.log 2>&1
tail -3 .dev/logs/opt-shadow.log
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_qwen4_qsa_sparse_gqa.py tests/test_qwen35_q4_mlp.py tests/test_qwen4_hc_fused.py tests/test_qwen35_moe_routed_decode.py >.dev/logs/opt-focused.log 2>&1
tail -6 .dev/logs/opt-focused.log
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q > .dev/logs/opt-suite.log 2>&1
tail -2 .dev/logs/opt-suite.log
