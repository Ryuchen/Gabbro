# 本地复核

在已配置的 oMLX 项目中使用。报告和 CSV 位于 .dev/results/d19，按 source、mode、case 区分实验。CSV 的 first_diff 由完整 token 列表重新计算，以关闭 MTP 的 serial 或 serial-long 为参考，从 1 起算，空值表示对齐。原始 JSONL 中的 first 是对上一轮固定深度 1 的比较，不能与 CSV 的 first_diff 混用。trial 0 是预热，已排除。

在干净的 5872dbca 或上一轮工作区使用 git apply --check 和 git apply 应用 D19 补丁。当前工作区已经修改，无需再次应用。补丁只含内核与回归测试。包内 D18 的 workspace.patch 是重建旧工作区的历史资料，单独使用本次内核补丁不依赖它。

复核已归档的数值只需要 Python 标准库，在项目根目录执行以下命令。

```sh
.dev/run python .dev/d19/results.py
```

复现实机测量需要同一台已配置的 Mac、项目内虚拟环境和原生扩展、Qwen4 兼容视图、缓存题库及 D17 基线。沿用 .dev/d18/README.md 中的前置步骤。包中不含模型、编译产物、环境或题库原文。使用独立副本和空的 .dev/results/d19 目录，保留 .dev/results/d18 输入。脚本使用独占创建。建议按照以下顺序串行执行。

```sh
.dev/d18/run .dev/d19/decay.py
.dev/d18/run .dev/d19/align.py both
.dev/d18/run .dev/d19/serial.py
.dev/d18/run .dev/d19/serial.py long
.dev/d18/run .dev/d19/align.py native
.dev/d18/run .dev/d19/isolate.py
.dev/d18/run .dev/d19/boundary.py
.dev/d18/run .dev/d19/propose.py 16384
.dev/d18/run .dev/d19/correct.py final
.dev/d18/run .dev/d19/correct.py tiled
```

旧实验 proposal8192 和 slice 分别由修改前的 propose.py 8192 和 correct.py slice 生成。若仅复测修复后的路径，使用已归档的旧记录做历史对比。isolate 和 boundary 的无后缀记录也是修复前的实测。before_test.py 仅在测试进程中从 before 导入原 GDN 内核，其他模块与测试保持工作区版本。sdpa.py 可单独复现全量测试遇到的 MLX 错误。

```sh
set -- -q tests/test_qwen35_gdn_prework.py tests/test_qwen35_gdn_norm_gate.py tests/test_mtp_depth_controller.py tests/test_qwen35_ane_prefill.py tests/test_mlx_lm_mtp_patch.py
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python .dev/d19/before_test.py "$@"
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest "$@"
```
