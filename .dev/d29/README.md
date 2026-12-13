# M1 Max 单请求实验 D29

本轮基于同一项目 D28 的 packed 配置。所有入口都使用项目内环境。运行前先进入已有本地工作区。需要 Qwen4-35B-A3B-oQ3e-mtp 兼容视图、MLX 扩展、D28 的私有注意力库和 Metal 计时库。本机均已准备好。复现构建见压缩包 .dev/d28/README.md，历史补丁不要重复套用。

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d29/run .dev/d29/serve29.py --mode both
```

OpenAI 兼容端点 http://127.0.0.1:18089/v1，仅绑定本机，单请求，Ctrl-C 退出。--mode base 为 D28 packed，也是新入口不传模式时的默认值。stable 仅启用草稿策略，gdn 仅调整卷积预处理和归一化门控布局，both 启用两项。保持原始混合量化、FP16 激活、SSD PLE、8192 步长、无前缀缓存和自适应 MTP 深度上限 3。退出进程即撤销替换。HTTP 服务允许深度历史跨请求保留，引擎对照清空历史。请避免多个进程同时加载模型做计时。

## 复核数据

在项目内运行 .dev/d29/run .dev/d29/results29.py。也可在解压目录用 Python 3.11 或更高版本直接运行 .dev/d29/results29.py，仅需标准库。输出为 .dev/results/d29 下的报告、逐请求 CSV 和 kernel.csv。原始 JSONL 中有请求的时间区间、逐步事件及资源计数。kernel.csv 中的 MoE 每批为 160 次调用，CPU 与进程资源按批计，时间列按单次调用计。其他算子每批一次。压缩包不含权重、编译产物、运行配置和私有服务日志。

## 重新测量

在同一项目副本内使用空的 .dev/results/d29，保留 .dev/results/d19/serial.jsonl 和 .dev/results/d25/verify.jsonl。计时文件使用独占创建。建议各命令依次执行。

```sh
mkdir -p .dev/results/d29
.dev/d29/run .dev/d29/routes29.py
.dev/d29/run .dev/d29/replay29.py replay
.dev/d29/run .dev/d29/replay29.py pair
.dev/d29/run .dev/d29/micro29.py
.dev/d29/run .dev/d29/recbench29.py
.dev/d29/run .dev/d29/pipebench29.py
for trial in screen confirm long isolate repeat rec
do
  .dev/d29/run .dev/d29/bench29.py "$trial" || break
done
.dev/d29/run -m pytest -q .dev/d29/test29.py
.dev/d29/run -m pytest -q tests/test_qwen35_gdn_prework.py tests/test_mlx_lm_mtp_patch.py -k 'qwen4_prefill_route or DepthController or depth_controller'
.dev/d29/run .dev/d29/smoke.py both
.dev/d29/run .dev/d29/results29.py
```

routes29 只收集所选专家索引，不用它比较速度。replay 的 1、2、4、8、16 是不同的分块交错间隔。pair 测试同一排名的复用和跨排名复用。GDN 的 h 表示按相邻注意力头分配，r 表示按相邻序列行分配，数字为线程组中的 SIMD 组数。递推内核 LxG 中 L 为每个值行使用的通道数，G 为每线程组中的 SIMD 组数。

recbench29 测量独立的 MLX-VLM 参考算子。pipebench29 测量本机 oMLX 实际选择的流水线内核，格式为每块 token 数乘以每个线程组的值行数。rec 轮在引擎中单测流水线内核，断言实际发生了调用。unused-warmup.jsonl 仅记录最初未命中参考算子的预热，排除在性能对照外。
