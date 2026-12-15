# Gabbro · 从 oMLX Native 到 M1 Max 单机推理

> 本文保留更名前的实验数据与当时的构建方式。当前命令和依赖见[项目首页](README.md)。

[项目首页](README.md) · [操作手册](src/gabbro/README.md) · [接口覆盖表](src/gabbro/routes.csv) · [历史 Python 中文文档](https://github.com/Ryuchen/Gabbro/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/README.zh.md)

这个 fork 从 [jundot/omlx 的 5872dbca](https://github.com/jundot/omlx/tree/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f) 保留了通用服务和客户端，在 [local/m1max](src/gabbro/) 下建立了一条可以独立启动的原生推理路径。研究对象是单台 Mac 上的单个生成请求。首 token 延迟、后续生成速度和生成结果是否改变，需要分开验证。

## 从研究到可用服务

| 阶段 | 交付内容 | 今天如何找到它 |
|---|---|---|
| 初期研究 | 对比分块、GPU 调度、量化解包、草稿验证成本和 CPU、GPU、ANE 分工。试验过 CPU NEON INT8、双缓冲、异步队列、动态微批及词表预测 | 下文列出实际进入原生服务的路径。实验参数和局部内核结果不能当作服务器默认行为 |
| [0.8.7](https://github.com/Ryuchen/Gabbro/commit/55f529a9) | 将推理循环迁到 C++，用 MLX 加载权重和构图，Metal 执行专用算子。引入原生分词、流式生成、模型接口及本地打包 | [模型执行](src/gabbro/cpp/model.h)、[分词](src/gabbro/cpp/tokenizer.h)、[生成循环](src/gabbro/cpp/decode.h) |
| [WebUI 与管理接口](https://github.com/Ryuchen/Gabbro/commit/80416f10) | 复用上游页面与静态资源，接入原生控制台、聊天、设置、模型管理、缓存、日志、用量和性能测试 | [Web 构建](src/gabbro/build-web)、[原生页面扩展](src/gabbro/web/)、[HTTP 接口](src/gabbro/cpp/api.h) |
| [v0.8.7r2](https://github.com/Ryuchen/Gabbro/pull/1) | 接入下表六项推理改动，修复 HC 与 GDN 舍入差异。迁移命令行、启动器、诊断和集群检查，区分前台运行与托管安装 | [CLI](src/gabbro/cpp/cli/)、[CLI 回归](src/gabbro/check-cli.cjs) |
| [v0.8.7r3](https://github.com/Ryuchen/Gabbro/pull/2) | 从可执行文件定位内置语料，修复独立配置目录或 Homebrew 环境下性能页返回 HTTP 400 的问题 | [发布包](https://github.com/Ryuchen/Gabbro/releases/tag/v0.8.7r3)、[基准实现](src/gabbro/cpp/activity.h) |
| [v0.8.7r4](https://github.com/Ryuchen/Gabbro/releases/tag/v0.8.7r4) | 小窗口归一化与常量复用、验证融合、跨 token 权重复用、长上下文缓存和更细的资源计数 | [内核对照测试](src/gabbro/check-kernels.cpp) 和下方实测 |

### 六项原生改动如何配合

设计参考 [Rapid-MLX 的 Qwen4 实现](https://github.com/raullenchai/Rapid-MLX/tree/8436db3c8b20c6d539cf8516c5e9948df52086e3/rapid_mlx)。构建和运行仍使用本仓库的 C++ 与 Metal 实现。

| 组件 | 工作方式 | 正确性边界 |
|---|---|---|
| GDN 递推 | 验证多个候选位置时记录每一步的循环状态 | 拒绝一部分候选时，按接受长度恢复状态和卷积历史 |
| 提示词查找 | 匹配生成尾部与输入中 16 至 64 个连续 token，从原文提议后续内容 | 只查原始输入，仍由目标模型逐位置验收 |
| MoE 路由 | 预填充按 256 个专家计数分组，将逆映射与 top-8 加权归约合并 | 保留各路输出的归约顺序 |
| 四流 HC | 合并归一化、混合、残差和布局兼容的 5/6-bit 投影 | 仅在 1 至 4 行的小矩阵合并相应投影，较大矩阵走分离路径 |
| 前缀复用 | 用前缀树找到已保存的状态快照，包含 GDN、PLE、KV 与草稿进度 | 只恢复完整检查点。不能随意裁剪更长分支的循环状态 |
| QSA 长上下文 | 每四个位置形成一块，选择最多 512 个完整块并处理尾部。长预填充使用基数选择和稀疏 GQA | Qwen4 文本上下文上限 65,536 token。16K 处的长块选择与验证缓存是两套独立机制 |

## r3 之后，时间花在哪里

### 读入提示与构图

[Weights](src/gabbro/cpp/weights.h) 将 PLE 表映射到文件。CPU 预取当前块需要的行，与首层计算重叠。热点缓存最多保留 131,072 行。模型加载阶段提前准备可复用的常量及布局兼容的权重，减少逐层重复构图。[计算图回放](src/gabbro/cpp/graph.h) 按请求、层号和窗口宽度隔离，注意力位置和 PLE 输入保持动态。

默认分块 1024，原生参数范围 32 至 8192。速度优先模式会把默认分块提高到至少 2048。性能页、服务端配置和基准预热统一使用生效值。不同分块可能改变浮点舍入，做数值对照时必须固定分块。

### 提出候选，再由目标模型确认

- **MTP** 根据实测耗时和接受情况调节 0 至 3 个草稿。候选词表只用于草稿，目标模型计算完整词表。采样、约束或分数调整可能使请求跳过 MTP。
- **ANE** 在支持的 M1 Max 配置下处理草稿模型的 `mtp.fc_embedding` 投影。默认 prompt 模式只处理提示来源的行。启动时与 GPU 对照，运行时查看 `ane_calls` 和 `ane_prompt_rows`。此路径使用 Apple 私有接口，系统更新可能影响兼容性。目标模型验证仍由 GPU 完成。
- **GDN** 把 2 至 4 个位置的递推放进一次 Metal 调度。先以独立输入与逐步 MLX 对照，若冷启动路径舍入不同，则继续逐步验证。保留 FP16 输出与每一步 FP32 检查点。
- **专家投影** 共享专家的 8-bit Gate/Up 权重在整个窗口复用。对于重复命中的 3-bit 路由专家，两个位置共享一次解包，使用两个独立的 FP32 累加分量。未配对位置继续单独处理。Down 投影没有跨 token 配对。
- **长上下文** 已处理至少 16,384 个 token 后，目标模型验证按 128 行扩展 K、V 和 QSA 索引。每次只返回有效区间的视图。若草稿被拒绝，下一次写入从已接受的逻辑位置开始。

### 服务与硬件边界

原生实现通过 C++20 调用 MLX 和 Metal，媒体桥接使用 Objective-C++。控制台与聊天界面复用上游模板和 12 种语言资源。服务还包括 TLS、密钥和会话、工具调用、MCP、部分图片与音频接口、模型注册与切换。语音识别依赖可选的 whisper.cpp 构建及对应模型。

[接口清单](src/gabbro/routes.csv) 对照固定上游版本，记录 147 条部分覆盖和 45 条未迁移的路由。接入页面不等于实现每个后端选项。集群命令中的规划和检查也不代表可以跨机执行完整推理。Qwen2 仅有部分代码路径，尚未实机验证。Qwen3 稠密模型不使用 Qwen4 的 ANE 草稿路径。

## 从源码构建

建议先看 [构建脚本](src/gabbro/build)。Git 仓库不携带语言模型、MLX SDK、编译缓存或完整发布包。普通源码检出与包含运行文件的独立包准备步骤不同。

1. 准备 Apple Clang、macOS SDK、Node.js 和 npm。原生服务还需要 json-c、PCRE2、OpenSSL 3、yaml-cpp。脚本读取 Homebrew 库的默认位置，OpenSSL 和 yaml-cpp 可通过 `OPENSSL_ROOT`、`YAML_CPP_ROOT` 指定。Web 模板的构建依赖写在项目内。
2. 准备兼容的 MLX C++ SDK。本机验证版本为 0.32.5，SDK 须含 `include/mlx`、`include/metal_cpp` 和 `lib` 下的 `libmlx.dylib`、`libjaccl.dylib`、`mlx.metallib`。
3. 要启用本文测试的 M1 专用路径，构建前应具备 `.dev/lib/d28/omlx_attention_kernels.metallib` 和 `.dev/lib/d31/omlx_quant_matmul_kernels.metallib`。两份文件齐备时脚本应用 attention 与 GEMM 补丁并定义 `M1_KERNELS`。缺少任一文件时，普通构建不能复现本文的专用内核成绩。
4. 将下面的 SDK 和模型路径替换为实际路径，在仓库根目录运行。

```sh
./local/m1max/build /path/to/mlx-sdk
./local/m1max/omlx --version
./local/m1max/serve --model /path/to/Qwen4-35B-A3B-oQ3e-mtp --port 18092
```

[serve](src/gabbro/serve) 是直接指定单个检查点的原生入口。[omlx serve](src/gabbro/omlx) 使用上游风格的模型父目录配置。开发构建产物在 `.dev/cpp` 内。要启用可选语音库，先按 [build-speech](src/gabbro/build-speech) 准备 whisper.cpp，再构建服务。

## 测量结果与取舍

测试机为 Mac Studio，Apple M1 Max，10 核 CPU、24 核 GPU、64 GiB 统一内存，macOS 27.2.1。使用 Qwen4-35B-A3B-oQ3e-mtp，同一组权重，FP16 激活，SSD PLE。以下为独立批次。只在同一批次内计算变化，不能把各批次的百分比相加。

### 逐项对照

单请求、贪心、MTP 固定深度 2、分块 1024、关闭前缀缓存。四条输入长度为 512、512、4096、8192 token。各预热输出 32 token，倒序各测 128 token。吞吐用总 token 数除以总时间。Decode 扣除每个请求的首 token 和首 token 用时。CPU 和进程能耗按每轮四个请求汇总，包含提示处理与生成，不含加载和预热。

| 批次与构建 | Prefill tok/s | Decode tok/s | CPU 秒 | 进程 J | MLX 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| 1 · r3 | 510.17 | 37.43 | 12.83 | 26.89 | 17.98 |
| 1 · 首轮原生改进 | 601.95 | 41.92 | 11.96 | 20.68 | 17.95 |
| 2 · 融合前 | 651.52 | 45.20 | 12.32 | 15.08 | 17.95 |
| 2 · GDN 融合 | 645.08 | 47.09 | 11.16 | 14.05 | 17.95 |
| 2 · 再加共享专家 QMM | 643.67 | 48.02 | 12.29 | 14.76 | 17.95 |
| 3 · 路由配对前 | 623.82 | 46.63 | 10.91 | 18.27 | 17.95 |
| 3 · 3-bit 路由配对 | 632.15 | 47.65 | 11.32 | 16.27 | 17.95 |
| 3 · 从 2K 起预留缓存的实验版 | 621.14 | 46.46 | 10.96 | 16.61 | 17.94 |
| 3 · 补测后基线，三轮 | 626.36 | 46.42 | 11.02 | 17.80 | 17.95 |
| 3 · 最终 16K 策略，两轮 | 639.02 | 45.98 | 11.49 | 17.45 | 17.95 |

第三批最初按基线、配对、预留、预留、配对、基线顺序测试。2K 起预留的实验版在 8192 输入下两次分别得到 42.13 与 50.09 tok/s。最终策略收窄了缓存启用范围。补测保留所有结果，短中提示没有稳定加速。

### 16,896 token 的重复请求

使用拼接的长提示，MTP 固定深度 3，每次生成 256 token。各版本先填充一次，再完整命中同一前缀两次。首次填充时基线读取约 587 MiB，其他版本均不足 1 MiB，文件缓存状态不同。下表只比较后两次命中，CPU 时间与能耗按单请求折算。

| 构建 | Decode tok/s | 验证秒 | CPU 秒 | 进程 J | MLX 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| 配对前 | 21.81 | 9.71 | 6.29 | 9.19 | 19.28 |
| 路由专家配对 | 22.69 | 9.39 | 5.96 | 7.03 | 19.28 |
| 配对与分块缓存 | 23.44 | 8.97 | 5.34 | 5.14 | 19.28 |
| 16K 策略复测 | 23.87 | 8.75 | 5.16 | 6.40 | 19.28 |

后两行在此长度走相同路径。实测收益只适用于这组负载，16K 是依据已有样本选取的边界。没有直接测量 DRAM 带宽、单独 GPU 功耗或整机电量。测试使用 macOS 进程归因能耗，系统调度和热状态会影响结果。

更早的自适应 MTP 对照中，上游 Python、历史优化 Python、r3 原生版分别为 58.16、69.18、42.67 tok/s。三者使用的分块、调度与计时边界不同，部分输出也不同。这组数据不能用于证明编程语言本身的速度差异，或宣称原生版全面超过上游。

### 如何核验

```sh
./local/m1max/check-kernels
./local/m1max/check-kernels --cold
./local/m1max/check-kernels --model /path/to/Qwen4-35B-A3B-oQ3e-mtp
node local/m1max/check-cli.cjs
```

内核测试分别覆盖预填充后的 GDN、冷启动、跨页写入、回滚、共享快照及重复专家。模型测试比较 40 层在 2、3、4 行窗口的输出。CLI 集成测试需要准备相应本地模型。启动原生 Qwen4 测试服务后另行执行 `./local/m1max/check-native 18092`，详见[运行手册](src/gabbro/README.md)。

使用相同输入 ID、分块与 MTP 深度，设置 `temperature=0`、`adaptive_mtp=false`、`return_token_ids=true`。比较首次填充时关闭 `cache_prompt`，比较复用时核实 `cached_tokens`。最终版本对齐了 1,792 个正式及 288 个预热输出 token。这个结果不保证所有模型、提示、采样或硬件均逐位一致。

性能页和接口可查看 `drafted`、`accepted`、`depth_counts`、`draft_wall_ms`、`verify_wall_ms` 等数据。分段时间包含等待与调度。可用时还会记录 CPU 时间、峰值内存、结束时进程占用、进程能耗和磁盘读写。只比较相同模式的计数。
