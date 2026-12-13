# M1 Max 单请求流水线、批量与 CPU 调度实验

2026-12-13，Qwen4-35B-A3B-oQ3e-mtp。项目内独立进程，借用三端 GDN 的现有实验路径，GPU 用仿射 Q8，ANE 用 INT8 权重，CPU 以 BNNS FP16 处理前 1024 个 QKV 输出。初始调度下限是 4096。仅在实验进程中允许更小的块并关闭首块自动合并。没有修改服务配置。没有增加同时请求数。

### 预填充

输入 4097 tokens，末尾 1 个走生成路径。生成 16 tokens，MTP 深度 1。每组预热 1 轮，轮换顺序测 3 轮，均无前缀缓存命中。每次 60 个三端 GDN 投影块，每块 2048 行，8 份 CPU 工作。固定 Python 代码续写。

| 模式 | 预填充 tok/s | 中位 tok/s | 首 token 中位 ms |
|---|---|---:|---:|
| serial，2×2048，仅预取第一块 | 702.6 / 703.6 / 719.5 | 703.6 | 5823.3 |
| lookahead，2×2048，计算首块时预取后块 PLE | 702.9 / 699.1 / 737.9 | 702.9 | 5829.0 |
| batch，1×4096 | 735.9 / 746.4 / 768.4 | 746.4 | 5488.8 |
| submit，1×4096，GDN 各块提前异步提交 | 736.4 / 719.8 / 746.6 | 736.4 | 5563.3 |

相同分块的两种调度输出哈希一致，改变分块后不一致。相对 lookahead，batch 的首 token 中位延迟短 340.2 ms，吞吐中位数高 6.2%，MLX 峰值多约 31 MiB。当前默认下限已允许整段 4096。额外异步提交只测了提交时点，未验证硬件执行重叠程度。重复提示可能从系统页缓存获益，不能推断冷盘表现。

### 生成

输入 2049 tokens，生成 128 tokens。MTP 一次把主 token 和草稿放进同一轮验证。固定深度 1 的逐轮速度为 74.1、55.2、71.9 tok/s，固定深度 2 为 67.0、64.5、63.8 tok/s。两组中位数为 71.9 和 64.5，均值为 67.1 和 65.1。输出哈希不同，无法把差异全部归因于验证宽度。样本量较小，仅建议本次配置先保留深度 1。

### CPU

sysctl 检出两组各 4 个性能核共享 12 MiB L2，2 个能效核共享 4 MiB L2。支持 NEON、FP16、FHM 和 DotProd，未报告 BF16、I8MM、SME 或 SME2。Mach 亲和性提示返回 46，QoS 可设置。单线程合成 512×2048 INT8 矩阵向量点积的 15 轮中位耗时，Background 20.07 µs，Utility 20.26 µs，User Initiated 20.70 µs。每轮新建线程，预热 32 次再计 128 次，检查结果与整数参考一致。反汇编确认 SDOT。此测试未追踪物理核驻留，只验证调度设置和指令可运行，调度优先级也可能受等待方影响。

第 0 层 2048 行真实权重和随机激活，使用三端 GDN，每种配置各测 2 个独立进程，每进程随机顺序预热 3 次、计时 15 次。split 是分片策略，现有扩展检测到可用的私有按簇调度接口。bnns 是直接给 BNNS 指定线程参数。数值均为请求的工作份数或线程参数，无法据此确定占用多少核。两轮 split4 的 CPU 部分中位数分别为 5.22 和 4.62 ms，split8 为 5.60 和 4.82 ms。整体各轮最短耗时的配置不同，不足以据此更改服务。每种配置抽样检查与 split8 的最大绝对差均为零。
## 复测

脚本依赖仓库现有 .dev/run、.dev/d11、.dev/prefill.py、MLX 与本地 oQ3e 权重视图。仅适用于这台 Mac 上的单进程实验。以下命令从仓库根目录依次运行。bench14.py 要求使用未用过的标签。check.py 可直接复核压缩包中随附的 first 结果。

```sh
.dev/run clang -O2 -Wall -Wextra .dev/d14/affinity.c -o .dev/d14/affinity
.dev/run .dev/d14/affinity
.dev/run clang -O3 -mcpu=apple-m1 -Wall -Wextra .dev/d14/qos.c -o .dev/d14/qos
.dev/run .dev/d14/qos
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/d14/cpu.py repeat
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/d14/bench14.py repeat
.dev/run python .dev/d14/check.py first
```

first.jsonl 的 trial 0 是预热，sha 是生成文本的 SHA-256。calls 统计三端 GDN 次数，ple 记录通知的下一块和当前块长度，submissions 记录额外的显式异步投影提交。peak_memory_bytes 来自 MLX，不含全部驱动内存。计数器可能重叠。原始测试为热身后固定输入，未清空系统页缓存。

Apple 资料包括 [Apple Silicon 调度说明](https://developer.apple.com/news/?id=vk3m204o)、[性能优化建议](https://developer.apple.com/documentation/apple-silicon/tuning-your-code-s-performance-for-apple-silicon/) 和 [旧版线程亲和性接口说明](https://developer.apple.com/library/archive/releasenotes/Performance/RN-AffinityAPI/index.html)。
