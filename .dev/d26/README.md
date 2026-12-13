# M1 Max 单请求实验 D26

## 本机试用

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d26/run .dev/d26/serve26.py --mode prose
```

OpenAI 兼容接口为 http://127.0.0.1:18086/v1，模型名 Qwen4-35B-A3B-oQ3e-mtp。按 Ctrl-C 停止。只在本机回环地址监听，单并发，无请求缓存。实验设置、编译缓存和临时文件在项目内。独立启动，不要同时加载其他推理服务做速度对比。

| 参数 | 直读 QSA 预填 | 验证选块 | MTP |
|---|---|---|---|
| boost（默认） | 开 | 原内核 | D25 自适应深度上限 3 |
| prose | 开 | 两步选块 | 固定深度 1，针对长英文续写试用 |
| split | 开 | 两步选块 | D25 自适应，供对照 |
| repeat | 开 | 两步选块 | 初始探测增加一次深度 1 和一次深度 2 的成本复测 |

D26 只供当前 M1 Max、模型视图和本地环境使用。仅作用于本次启动的 Python 进程。保留原量化和 FP16 激活，PLE 在 SSD 映射。两步选块遵从现有 QSA 可用性检查，针对 4 个索引头、每头 128 维、FP16、最多 8192 个压缩块的输入。按本模型四合一压缩，覆盖约 32K。短输入可能完全不调用，未改变短输入的原注意力算法。

## 复核数据

在本机环境运行 .dev/d26/run .dev/d26/results26.py，读取逐请求 JSONL 并生成 CSV 和表格。归档包含结果、时间记录和所依赖的先前实验脚本。没有模型、服务配置、虚拟环境和二进制库。当前工作区不要再次应用历史补丁。

若要完整重跑，用已有本地环境的项目副本，清空副本内的结果路径或在副本中另建空的 .dev/results/d26。保留 .dev/results/d25/verify.jsonl。需项目内 .venv、Qwen4 模型视图、MLX 原生扩展、D23 私有注意力库和 Metal 计时库。参见 .dev/d23/README.md 和 .dev/d25/README.md。测试进程串行执行。计时文件使用独占创建以保留原始记录。

```sh
mkdir -p .dev/results/d26
.dev/d26/run .dev/d26/check26.py
.dev/d26/run -m pytest -q --confcutdir=.dev .dev/d26/test26.py
.dev/d26/run .dev/d26/replay26.py
.dev/d26/detail .dev/d26/profile26.py
.dev/d26/run .dev/d26/selector26.py
.dev/d26/run .dev/d26/bench26.py
.dev/d26/run .dev/d26/bench26.py steady
.dev/d26/run .dev/d26/bench26.py repeat
.dev/d26/run .dev/d26/results26.py
.dev/d26/run .dev/d26/smoke.py split
.dev/d26/run .dev/d26/smoke.py prose
```

profile26 只用于定位耗时，拆分 Metal 命令缓冲区会显著影响速度。replay26 保存 MoE 验证窗口回放，selector26 保存单独选块测试。bench26 使用正常命令缓冲区调度，预热时同时运行两种选块内核核对掩码，正式计时只走各自的路径。
