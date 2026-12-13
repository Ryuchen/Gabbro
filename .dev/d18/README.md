# M1 Max 复核包

报告与 CSV 在 .dev/results/d18 中，HTML 可离线查看两道题的 40 层曲线。脚本用于同一台 Mac 上已配置的 oMLX 项目，需原有的项目内 Python、MLX、已编译的 oMLX 原生扩展、基线 attention 备份、模型兼容视图及 D17 的基线导出。工作区基于 5872dbca。已有改动附在 workspace.patch 中，在原工作区不用重复应用。包内没有模型、运行环境、预编译文件或题库正文。

只复核指标可在项目内运行 `.dev/run python .dev/d18/results.py`。此脚本读取既有记录，验证两次运行的输入摘要、与上轮的文本摘要、各层覆盖以及校验后的完整 token 序列。首次分叉位置从 1 起算，CSV 中空白表示未分叉。layers.csv 包含每份投影和每层隐状态的误差。fraction 为不等元素占比，relative_rms 用参考值均方根作分母。计分器使用的文本与引擎输出的 token 流分开记录。

## 从头重跑

在已配置项目的副本中执行，保留原来的 .dev/results/d17 和 .dev/lib/main。D18 原始数据文件使用独占创建，复测请使用空的 .dev/results/d18 目录。各项测试按顺序启动，避免多个引擎争用统一内存。C++ 扩展已存在时无需重建。

```sh
mkdir -p .dev/results/d18
.dev/run sh .dev/d17/prepare.sh
.dev/run sh .dev/d8/build.sh
sh .dev/d18/build.sh
.dev/d18/run -m pytest --confcutdir=.dev -q .dev/d18/test_experiment.py .dev/d8/test_native.py
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_mtp_depth_controller.py tests/test_qwen35_ane_prefill.py
.dev/d18/run .dev/d18/pipe.py
.dev/d18/run .dev/d18/pipe.py extended
.dev/d18/run .dev/d18/engine.py
.dev/d18/run .dev/d18/cases.py stock
.dev/d18/run .dev/d18/cases.py current
.dev/d18/run .dev/d18/audit.py
.dev/d18/run .dev/d18/verify.py
.dev/d18/run .dev/d18/gate.py
.dev/run python .dev/d18/results.py
```

D18 只使用 D11 中的混合量化加载方式和第 0 层权重读取器。D18 中新加的 NEON INT8 内核仅在 pipe.py 的 neon 组调用，不转换模型或 KV。pipe.py 只用于第 0 层投影微基准。engine.py 复用已存在的控制器和 D17 启动器，在稳定深度 1 使用 C++。audit.py、verify.py、gate.py 独立检查数值误差，固定深度 1。两端各 8 次复跑都与上轮文本摘要相同，此结论只对本次归档有效。复核脚本的断言会报告不同结果。
