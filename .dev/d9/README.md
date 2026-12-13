# M1 Max 单请求 Metal 融合实验

在已有的 oMLX 项目根目录运行。需要该机的项目内 .dev/run、.venv、.dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp 以及上一轮 C++ 扩展。归档里附有扩展源码。已验证的工作区为 feature/qwen4-m1-max-prefill，基于 5872dbca，保留前几轮 12 个文件的工作区差异。未打包权重、虚拟环境和二进制。不要在服务进程中导入该实验。

## 直接试用

```sh
.dev/run python -u .dev/d9/run.py --tokens 128 --prompt '为什么月亮会有不同的形状？'
```

默认模式 all 同时启用 GDN、Hyper Connection 和 MoE Router 融合，在单独进程中对一个请求流式输出。只支持当前模型布局、Apple M1 Max、FP16、贪心、MTP 固定深度 1、单请求。复用上一轮原生协程和 49 个分段计算图，其他形状仍走原有适配器。仅在目标模型的两行验证时执行三项融合，首 token 和其他窗口保留原路径。要对照上一版，可在命令中添加 `--chat-mode gdn`。没有开启并发、量化重打包或常驻服务。脚本使用断言检查工作区和模型假设，请勿以 Python 优化模式启动。

## 复测

如需重建扩展，运行第一行。每次基准给一个未使用过的标签。先执行单测，再运行 4 轮交替顺序对照。默认对照 gdn 与 all，再用工作区原路径对照 all 的中文 JSON、英文复述和短答。

```sh
.dev/run sh .dev/d8/build.sh
.dev/run env PYTHONPATH="$PWD/.dev/d9:$PWD/.dev/d8:$PWD" HF_HUB_OFFLINE=1 python -m pytest -q --confcutdir=.dev .dev/d9/test_mixed.py .dev/d8/test_native.py
.dev/run python -u .dev/d9/run.py repeat01 --chat-test
.dev/run python .dev/d9/summarize.py .dev/results/d9/repeat01.jsonl --final
.dev/run python .dev/d9/cycles.py .dev/results/d9/repeat01.jsonl
```

| 参数 | 含义 |
|---|---|
| all | 默认试用，C++ 解码、GDN、Hyper Connection 和 MoE Router 三项融合同时运行 |
| audit_all | 同时核对三项输出、状态和专家选择，不计入测速 |
| plain | 当前工作区原路径 |
| native | 前一轮 C++ 图复用与解码协程 |
| gdn | native 加混合位宽 Metal 投影与带回滚数据的 GDN 融合 |
| combo | gdn 加 Hyper Connection 实验 |
| audit | 逐位检查 GDN 和 Hyper Connection，强制同步，不计时 |
| fused | Python 驱动两项 Metal 实验，未列入本次正式对照 |

micro.py、hcmicro.py、router.py 用合成输入分别筛查混合投影、Hyper Connection 和专家路由，均用 .dev/run python .dev/d9/文件名 执行。结果为批量提交后同步的平均微秒数，包含主机提交时间。权重复用、并行度和整模型不同，不能按层数外推。

## 代码范围

projection.py 复用项目中 row_exact_qmv 的 Metal 模板，给 5 或 6 位 QKV 和 8 位 Z、BA 各自的解码逻辑分配线程组。replay.py 在卷积、归一化、状态递推和输出门控的融合内核中额外写出 K、V、A、B。回滚仍执行原有 replay_state。mixed.py 负责权重绑定、缓存记录与精度检查。hyper.py 比较两行共用权重与各行独立执行。router.py 同时提供投影加 Top-8 融合实现和独立微基准。每种原生模式使用独立的图实例，防止切换模式后沿用旧内核。

本实验在隔离进程里临时替换类方法，依赖本机 MLX 和 oMLX 的内部接口及内核模板。只针对上述布局，未覆盖共享服务、多请求和动态模型热切换。上游合入前需要把模板扩展放回原内核生成器，补齐适用条件与运行时自检，并验证其他芯片和量化布局。

另测 MoE 投影、Softmax 与 Top-8 合并。routing 仅逐位校验，moe 在 gdn 上加路由内核。每组正式计时两轮。

```sh
.dev/run python -u .dev/d9/run.py route01 --variants routing gdn moe --tokens 128 --reps 2
.dev/run python .dev/d9/summarize.py .dev/results/d9/route01.jsonl
```

归档中的 triple.jsonl 记录默认配置的实测。cycles 条目依次为验证毫秒、线程 CPU 毫秒、输出 token ID、草稿长度、是否来自 ContextCopy。trial 为 0 表示预热或审计，正数为正式轮次，负数为聊天。计时汇总 CSV 不含预热与审计。triple.cycles.csv 分析草稿被接受或拒绝后下一轮的计时，排除最后一个可能触及生成上限的周期。运行时直接显示的内核计数仅涵盖 Python 调用。图复用后的其余层在 C++ 中执行，审计模式逐层检查所有目标调用。

## M1 Max 线程组和 Q3 布局实验

新增 tuned 和 q3 两种可选模式，以及 audit_tuned 和 audit_q3 校验模式。默认试用仍为 all。q3 在 tuned 基础上多保留 11.25 GiB 专家权重。复测和数据说明见 ../d10/README.md。
