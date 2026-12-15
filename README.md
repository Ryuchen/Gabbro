# Gabbro · 辉长岩

Gabbro 是为 **Mac Studio · M1 Max · 10 核 CPU · 24 核 GPU · 64 GiB 统一内存** 维护的单机 C++20 推理服务。目标是缩短单请求的首 token 等待时间，提高持续生成速度，同时控制内存、SSD 读写和能耗。项目由 [oMLX](https://github.com/jundot/omlx) 的原生分支演进而来，保留上游许可与贡献归属。

[使用手册](src/gabbro/README.md) · [接口范围](src/gabbro/routes.csv) · [历次优化与实测](README.zh.md) · [完整研究记录](HISTORY.md)

## 运行

已有本机 SDK 缓存时，执行以下命令。第一次构建需提供含 `include` 和 `lib` 的 MLX 原生 SDK，将第一行改为 `make build MLX_SDK=/path/to/sdk`。依赖见[构建说明](src/gabbro/README.md#构建和边界)。

```sh
make build
./gabbro --help
./gabbro serve --model-dir /Volumes/T1000/models/mlx-community --host 127.0.0.1 --port 8000
```

`--model-dir` 指向包含各个模型目录的父目录。首次打开 [管理页](http://127.0.0.1:8000/admin) 配置访问密钥。API 根地址为 `http://127.0.0.1:8000/v1`。按 Ctrl-C 结束前台进程。运行时默认数据目录为 `.dev/cpp/home/.gabbro`，可用 `GABBRO_BASE_PATH` 或 `--base-path` 覆盖。仓库不会代管系统服务。

## 兼容范围

构建和启动时都要通过 [本机硬件检查](src/gabbro/cpp/host.h)。目标为 Mac Studio `Mac13,1`，Apple M1 Max，8 个性能核、2 个能效核、24 核 GPU 和 64 GiB 统一内存。检测失败或规格不符时程序退出。相同配置的机器也能通过检查，程序不读取序列号。

- 在本机回归的模型为 Qwen4-35B-A3B-oQ3e-mtp 和 Qwen3-0.6B-4bit。新模型要分别确认模型结构、分词器、量化布局和缓存行为。能列出模型不代表能运行。
- 保留本机 WebUI、聊天、流式 API、模型管理、提示缓存、用量、单请求基准、准确率评测、MCP 和外部客户端启动器。部分媒体功能需要可选依赖。
- 服务端使用 C++、Objective-C++ 和 Metal。Node.js 用于构建界面和测试。服务只在本机执行推理。
- MLX 与 ANE 的部分接口、原有提供方标识、`OMLX_*` 环境变量、缓存请求头和配置导入格式保留兼容名称。版本字符串沿用原生基线 0.8.7r4，仓库版本以 Git 提交为准。

## 一次请求经过哪些优化

| 阶段 | 原生实现 | 解决的问题 |
|---|---|---|
| 读取模型 | 映射 SSD 上的 PLE 表，CPU 提前取行，统一内存缓存热点行 | 减少重复读取，让取数与首层计算重叠 |
| 处理提示词 | 可调分块，QSA 稀疏注意力，按专家分组的量化矩阵乘法 | 控制长提示的临时内存和无效计算 |
| 产生草稿 | MTP 自适应深度、提示词续写查找、草稿候选词表，可选 ANE 投影 | 缩短提出候选 token 的时间 |
| 验证草稿 | C++ 计算图回放，GDN 多步递推，共享专家与路由专家跨 token 复用权重 | 减少 GPU 调度和重复解包，目标模型保留完整词表验证 |
| 接受或回滚 | 保留逐步 FP32 状态，按接受长度恢复上下文，长序列分块追加 KV 和索引 | 草稿被拒绝后，下一步仍读取正确的前缀 |
| 重复请求 | 按前缀查找不可变快照，按容量回收，支持部分 SSD 缓存场景 | 分开衡量第一次处理和后续复用的成本 |

## 源码与验证

| 路径 | 职责 |
|---|---|
| [src/gabbro/cpp](src/gabbro/cpp) | 服务、CLI、模型、Prefill、Decode、MTP 与缓存 |
| [src/gabbro/metal](src/gabbro/metal) | 本机 QSA 与 MoE 特化内核 |
| [kernels](kernels) | 上游 MLX、Metal 和 ANE 源码。编译清单见 [build-quant](src/gabbro/build-quant) |
| [web](web) | 页面、静态资源和 12 种语言的界面文案 |
| [data](data) | 吞吐语料与评测数据 |
| [third_party](third_party) | 原始许可和来源说明 |

`make check` 运行界面、CLI 和管理接口检查，需要在 `.dev/cpp/models/Qwen3-0.6B-4bit` 准备测试模型。`make check-kernels MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp` 逐层检验原生内核。模型权重、SDK、缓存与本机配置均不提交。

本次更名在 M1 Max 上验证了默认策略和 `cost` 策略，各 10 条无前缀缓存的贪心请求。合计 2,176 个 token ID 与更名前参考序列一致。此结果只覆盖本次样本，不保证中间张量逐位一致。历史性能表对应各自标注的构建和条件。

[Apache 2.0](LICENSE) · [版权与归属](NOTICE)
