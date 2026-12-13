# M1 Max 上的 oMLX 官方题库对照

本包保存本地对照的脚本、工作区补丁和原始指标，适用于已有的项目隔离环境。打开 HTML 即可按题库、选项差异、截断和协同路径筛选。查看报告无需运行模型。文件中没有模型、题库原文、虚拟环境、预编译扩展或访问凭据。

## 对照范围

- oMLX 0.8.6rc1，主线提交 `5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f`。工作区 `feature/qwen4-m1-max-prefill` 的既有改动记录于 `.dev/results/d17/workspace.patch`，在原工作区无需再次应用。
- Python 3.11.18，MLX 0.32.5，mlx-lm 0.32.3.dev8+g0d4d3d04f，mlx-vlm 0.8.1，Transformers 5.25.1，nanobind 3.1.0。两版均用项目内已有的 Qwen4-35B-A3B-oQ3e-mtp 兼容视图。使用本机现有 Apple Silicon 扩展和 ANE 运行时。
- 基线与实验版在进程中分别加载不同的 oMLX 源码。实验版还用加速启动器加载进程内补丁，所以直接启动普通 HTTP 服务时不一定会启用此配置。对照没有修改常驻服务。只在该模型、深度一、单请求、贪心条件下验证。
- 首次优化版预热因 MLX 跨线程延迟求值失败，未产生测量记录。已在启动器中改成由推理线程创建、物化 CPU/GPU 切分后的权重。通过预热的全新进程执行正式测试。主样本先基线后实验版，10 道长题先实验版后基线。
- 为记录路径，实验版在答题时启用了 ANE 操作计数。定长测速沿用官方计时器，两个版本都启用对应计数器。默认不启用之前取消的全链路 INT8 实验。

## 原工作区复测

在原项目根目录执行。使用项目内的 .dev/run、.venv、.dev/checkpoints、.dev/lib/main、已编译内核及其对应源码。已有的 .dev/d17/base 会重复使用。不要覆盖原始记录，每轮给三个标签换成新的名称。若需重建 C++ 扩展，可先用 `.dev/run sh .dev/d8/build.sh`。

```sh
.dev/run sh .dev/d17/prepare.sh
.dev/run python -u .dev/d17/compare.py main base2
.dev/run python -u .dev/d17/compare.py opt opt2
.dev/run python -u .dev/d17/compare.py main extra2 longonly
.dev/run python .dev/d17/report.py base2 opt2 extra2
```

生成报告会更新同名 HTML 和两张 CSV。若只想从包内的现有 JSONL 重建报告，运行 `.dev/run python .dev/d17/report.py`。不需要联网或执行模型。需要基线一致的 oMLX 题库和评测模块。报告检查题号、题目哈希、提示哈希、长度、标准答案、生成状态、缓存及协同计数。

## 字段

- JSONL 中题号 index 从 0 开始，CSV 中 number 从 1 开始。source_row 为完整题库经官方加载器规范化后的顺序，从 1 开始。item 和 prompt 为标准化条目与消息的 SHA-256。sha 对应评分器的原始回复或测速流最终文本。JSON 使用排序键和 UTF-8 编码计算哈希。
- stock、current 分别对应基线和实验版。stockextra 对应单独的基线长题复测。测速 trial=0 为预热，stockextra-speed.jsonl 只有预热。所有预热均未计入指标。
- 答题的 elapsed 是每次引擎 chat 的墙钟时间。tok 为实际生成长度。空白选项保留官方判分。starts 为本次请求进入实验性 C++ 验证循环次数。ops 是本次的异构 GDN 投影次数。plans、reused、router、fused 是内部路径诊断值，不能相加当作 token 数。
- 测速 CSV 各项 delta_pct 为相对基线的百分比变化。延迟的负值表示更快。内存值为 MLX 报告的字节数，不能代表整个进程或系统。分端时间可能重叠，不能相加作为首 token 延迟。

另有 stockextra-repeat.jsonl 记录顺序复核。每个数据集从主样本第一题开始等间隔抽取十道，共 30 题，在优化版结束后重新跑基线。题号为各自复测组内的编号，按 item 哈希与主样本关联，复测不参与计分。
