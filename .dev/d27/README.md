# M1 Max 单请求实验 D27

适用于当前项目的 Mac Studio M1 Max 和 Qwen4-35B-A3B-oQ3e-mtp 兼容视图。项目基于 5872dbca 和已有本地改动。实验不需要另装全局软件，输出与配置留在项目 .dev 内。

## 独立服务

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d27/run .dev/d27/serve27.py --mode refresh
```

OpenAI 兼容接口 http://127.0.0.1:18087/v1，模型名 Qwen4-35B-A3B-oQ3e-mtp。仅本机访问，单并发。按 Ctrl-C 停止。不要同时加载另一份模型做速度比较。进程内按当前模型的形状替换部分验证内核，退出后失效。所有模式沿用 D25 直读 QSA 预填，分块上限 8192，保留原始混合量化、FP16 激活和 SSD PLE。请求前缀缓存关闭。

| 模式 | 说明 |
|---|---|
| base | 本入口的默认配置，沿用 D25 boost，自适应 MTP 深度上限 3 |
| head | 仅优化多行验证的 6-bit 词表输出投影 |
| both | 在 head 基础上调整 3 行与 4 行 MoE 验证的线程组布局 |
| refresh | 在 both 基础上按需重测疑似过时的浅层耗时 |
| prose | D26 prose 加上 head，固定 MTP 深度 1，使用两步 QSA 选块 |

服务器没有测试探针。引擎基准每个请求清空深度历史，HTTP 可以保留历史。服务输出不会自动复现基准中的速度。D27 不涉及 ANE 或模型精度变更。

## 数据复核

在已配置的本机项目运行 .dev/d27/run .dev/d27/results27.py，可从逐请求记录重建主 CSV、kernel.csv 和汇总表。结果在 .dev/results/d27。内核表的 logical_GBs 用完整词表的压缩权重、缩放及偏移的字节数除以 Metal 覆盖时间估算，无法直接测出 DRAM 实际读取量。进程内存、磁盘、CPU 和 Metal 每次测量的数字均保存在 JSONL 中。

## 重新测量

在相同工作区的副本里用空的 .dev/results/d27，保留 .dev/results/d19/serial.jsonl 和 .dev/results/d25/verify.jsonl。计时文件以独占方式创建。需相同的模型兼容视图、项目内虚拟环境、MLX 扩展、D23 私有注意力库和 Metal 计时库，参见 .dev/d23/README.md 与 .dev/d25/README.md。归档没有权重、编译产物、运行时配置与服务日志。历史 workspace-D20.patch 用于查阅，当前工作区不要重复应用。

```sh
mkdir -p .dev/results/d27
.dev/d27/run .dev/d27/sweep27.py
.dev/d27/run .dev/d27/bench27.py short
.dev/d27/run .dev/d27/bench27.py long
.dev/d27/run .dev/d27/bench27.py steady
.dev/d27/run .dev/d27/bench27.py confirm
.dev/d27/run .dev/d27/bench27.py stress
.dev/d27/run .dev/d27/results27.py
.dev/d27/run -m pytest -q --confcutdir=.dev .dev/d27/test27.py
.dev/run python -m pytest -q tests/test_row_exact_qmv.py tests/test_qwen35_moe_routed_decode.py -k test_m1_max
.dev/d27/run .dev/d27/smoke.py refresh
.dev/d27/run .dev/d27/smoke.py head
```

stress 单独检验错误计时的影响。仅该组把控制器首次收到的深度 1 和深度 2 有效计时替换为首轮第 7 次请求的实测值。端到端时钟不变。不要将这组结果混入日常提速统计。跟踪记录中的 actual_ms 为原始计时，ms 为传给控制器的值。固定深度没有自适应控制器事件。
