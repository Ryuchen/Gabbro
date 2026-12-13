#!/bin/sh
set -u
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_row_exact_qmv.py tests/test_mtp_depth_controller.py tests/test_qwen35_moe_verify_window.py tests/test_mlx_lm_mtp_patch.py >.dev/logs/d3focused.log 2>&1
tail -3 .dev/logs/d3focused.log|cut -c1-160
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q >.dev/logs/d3suite.log 2>&1
tail -2 .dev/logs/d3suite.log|cut -c1-160
