# D30 · M1 Max 单请求解码实验

针对本地 Mac Studio 的 Qwen4-35B-A3B-oQ3e-mtp 兼容视图。项目在 5872dbca 和此前的本地修改之上。工作目录已有独立虚拟环境、MLX 扩展、D28 的注意力库和 Metal 计时库。模型及编译要求见 D23、D25、D27、D28 的 README。归档保留实验脚本与原始记录，不含权重和编译出的库，不能单独安装成服务。

## 本机试用

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d30/run .dev/d30/serve30.py --mode guard
```

OpenAI 兼容地址为 http://127.0.0.1:18090/v1，模型名为 Qwen4-35B-A3B-oQ3e-mtp。仅绑定本机，Ctrl-C 退出。可用 --port 另选端口。避免同时启动多个模型实例。启动器为本地模型视图启用 trust_remote_code，使用 .dev/d30/runtime 独立配置，保持单请求、FP16 激活、SSD PLE、8192 预填步长、无前缀缓存、MTP 自适应深度上限 3。服务可以保留跨请求控制器历史，基准会清空该历史。

| --mode 参数 | 行为 |
|---|---|
| base | 默认，沿用 D28 packed，同时使用 D27 refresh |
| guard | 在当前 MTP 状态保持零拒绝、已两次接受第三个草稿且当前深度为 3 时启用部分词表，首次记录拒绝后退回原草稿路径 |
| both | guard 加上 2、3、4 行路由专家的专用 Metal 内核 |

用 temperature=0 试验贪心路径。主模型仍计算全词表。补丁只在本进程内生效，退出后无需恢复其他服务或模型配置。多并发及随机采样未做性能验收。

## 复核现有记录

在项目内运行 .dev/d30/run .dev/d30/results30.py。也可在归档解压目录用 Python 3.11 或更高版本直接运行 python3 .dev/d30/results30.py，仅读写解压目录的 .dev，使用标准库。输出位于 .dev/results/d30。报告的表格由脚本生成，正文分析针对本次记录撰写。M1-Max-oMLX-D30.csv 列出正式请求，kernel.csv 列出算子回放。原始 JSONL 包含预热、生成 ID 及 Metal 时间线。http-*.json 仅含固定测试题的响应和计数。

## 重新测量

使用本机项目副本及空的 .dev/results/d30。保留 .dev/results/d19/serial.jsonl、.dev/results/d25/verify.jsonl 和 .dev/results/d25/holdout.jsonl，供逐 token 比对。不要覆盖已有实验文件。主实验按顺序运行，禁止并行加载多份模型。解压工具若未保留可执行权限，先恢复 .dev/run 和 .dev/d30/run 的权限。

```sh
mkdir -p .dev/results/d30
.dev/d30/run .dev/d30/replay30.py
.dev/d30/run .dev/d30/bench30.py moe
.dev/d30/run .dev/d30/bench30.py head
.dev/d30/run .dev/d30/shadow30.py
for trial in verify long offset repeat
do
    .dev/d30/run .dev/d30/bench30.py "$trial"
done
.dev/d30/run .dev/d30/smoke.py base
.dev/d30/run .dev/d30/smoke.py both
.dev/d30/run -m pytest -q .dev/d30/test30.py
.dev/d30/run -m pytest -q tests/test_qwen35_moe_routed_decode.py tests/test_mlx_lm_mtp_patch.py -k 'm1_max_three_bit or coarse_head or coarse_draft_head or greedy_verify_targets'
.dev/d30/run .dev/d30/results30.py
```

fuse30.py 依赖当前版本的 Metal 源码模板。更换 oMLX 或 MLX 版本后需重新回放，重新确认浮点结果及每个尺寸的性能。short 是用于证明舍入差异的反例，只出现在回放中。
