<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg">
  <img src="docs/images/icon-rounded-light.svg" width="72" height="72" alt="Gabbro">
</picture>

# Gabbro · 辉长岩

**给一台 Mac Studio 写的本地大模型推理服务。** Gabbro 关注单个请求的两个指标。提交长提示词后多久看到第一个 token？之后每秒能读到多少个 token？它把模型加载、分词、推理、缓存和 HTTP 服务放在同一个原生进程里，提供浏览器管理页和兼容 OpenAI 常用调用方式的接口。

[快速开始](#快速开始) · [一次请求如何执行](#一次请求如何执行) · [实测与解读](#实测与解读) · [验证改动](#验证改动) · [源码导航](#源码导航)

## 运行边界

| 项目 | 当前实现 |
| --- | --- |
| 机器 | Mac Studio `Mac13,1`，Apple M1 Max，8 个性能核和 2 个能效核，24 核 GPU，64 GiB 统一内存 |
| 执行方式 | 单机，单进程保留一个活跃模型，串行生成。并发参数控制等待队列 |
| 技术栈 | Rattle、C++20、Objective-C++、Metal。Node.js 用于构建 WebUI 和运行测试，推理无需 Python 或 MLX |
| 支持的模型 | `Qwen4-35B-A3B-oQ3e-mtp` 和 `Qwen4-35B-A3B-oQ4e-mtp`，用于验证 MoE、稀疏注意力、MTP 和 ANE |

构建和启动都会[检查硬件](src/gabbro/cpp/host.h)。相同配置的机器可以通过，程序不读取序列号。检测不到 GPU 核数或任一规格不符时，程序会退出。仓库只维护这套配置。

只支持 **Qwen4-35B-A3B**。[权重加载器](src/gabbro/cpp/weights.h)要求 MLX oQ3e-MTP 或 oQ4e-MTP 布局、7 个原始 safetensors 分片、40 层、256 个专家（每次激活 8 个）、128 个 PLE 分区和 6-bit 输出投影。目录还须包含 `config.json`、`tiktoken.model` 和 `tokenizer_config.json`。自动发现按配置和文件检查，重命名其他模型不会使其兼容。

## 快速开始

从 v0.9.1 升级时，请将启动脚本中的环境变量前缀改为 `GABBRO_`，客户端缓存控制头改为 `X-Gabbro-Cache` 和 `X-Gabbro-Cache-Store`。第三方客户端的服务商标识改为 `gabbro`。WebUI 使用独立的会话和浏览器存储，升级前请先导出需要保留的聊天记录，升级后重新登录。

### 1. 编译

准备 Xcode 的 C++ 和 Metal 编译器、Python 3、Node.js 与 npm、Apple metal-cpp 头文件、CMake、PCRE2、OpenSSL 3 和 yaml-cpp 0.8。头文件目录应包含 `Metal/Metal.hpp` 和 `Foundation/Foundation.hpp`。首次构建时 npm 会准备 WebUI 依赖，[build-json-c](src/gabbro/build-json-c) 会下载并校验固定版本的 json-c，使用 CMake 在项目内编译。后续构建可复用缓存。

在仓库根目录执行以下命令，把第一行的路径换成metal-cpp 头文件目录。

```sh
make build METAL_CPP=/path/to/metal-cpp
./gabbro --help
./gabbro serve --help
```

[构建脚本](src/gabbro/build)将依赖副本、编译缓存、WebUI 和二进制放在 `.dev/cpp/`。已有头文件缓存时直接运行 `make build`。模型权重需另行准备。

### 2. 启动本机服务

```sh
./gabbro serve --host 127.0.0.1 --port 8000 \
  --model-dir /Volumes/T1000/models/mlx-community
```

`--model-dir` 指向**包含 Qwen4 检查点的父目录**。例如，上面的路径下可以有一个名为 `Qwen4-35B-A3B-oQ3e-mtp` 的文件夹，里面存放配置、分词器和权重分片。

打开 [管理页](http://127.0.0.1:8000/admin)，完成首次设置并确认模型列表。可在这里管理模型、查看资源和用量、聊天、运行吞吐与准确率测试。按 Ctrl-C 停止前台服务。

默认配置位于 `.dev/cpp/home/.gabbro/`。做实验时可以用 `--base-path` 指定独立目录，避免覆盖常用设置。命令行参数优先于环境变量和配置文件，部分显式参数会写入配置。

### 3. 发出第一条请求

在另一终端将管理页配置的密钥放入 `GABBRO_KEY`，用模型列表返回的 ID 替换示例模型名。若本机未启用鉴权，去掉两处 Authorization 请求头。

```sh
curl -fsS http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $GABBRO_KEY"

curl -fsS -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GABBRO_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-oQ3e-mtp",
    "messages": [{"role": "user", "content": "用两句话解释辉长岩是怎样形成的。"}],
    "temperature": 0,
    "max_tokens": 128,
    "stream": true
  }'
```

接入客户端时填写 `http://127.0.0.1:8000/v1`。需要排查接口兼容性时，先查[路由覆盖表](src/gabbro/routes.csv)。开发入口 `src/gabbro/serve` 默认使用端口 `18092`，参数与上面的日常入口不同，详见[原生服务手册](src/gabbro/README.md)。

## 一次请求如何执行

Qwen4 MoE 的 40 层调度、预填充、解码、采样和图回放由 [Rattle 计划](engine/layers)控制。Rattle-Metal 将这些计划编译成 ARM64 代码，将[模型算子](engine/kernels)编译成 Metal 源码。仓库随附[生成产物](docs/TESTING.md#rattle-生成代码)，常规构建无需安装 Rattle 工具链。

服务、CLI 和性能剖析工具共用 Gabbro 的 [C++ 张量](kernels/include/gabbro/tensor.h)、[共享内存池](kernels/include/gabbro/storage.h)和 Metal 命令队列。Prefill、Decode、MTP、视觉编码和 LoRA 均走这套运行时。权重继续沿用 MLX 文件布局，遇到不支持的输入会报错。健康检查返回 `C++/Metal`。为兼容旧客户端，`mlx_peak_bytes` 等字段保留名称，当前记录原生张量池的计数。

### Prefill · 从提示词到第一个 token

1. **检查前缀。** 对话开头与已有快照匹配时，恢复可复用的状态，只计算余下输入。内存缓存按容量回收，支持的场景还可把前缀检查点写入 SSD。
2. **准备输入。** PLE 表按行从映射文件读取。CPU 提前取出将用到的行，让 SSD 读取与首层计算重叠。热点行留在统一内存中，减少重复访问。
3. **分块计算。** 提示词按块送入 GPU。QSA 为长上下文筛选注意力位置，完整键块超过 512 个时，用 Metal 基数选择保留得分最高的 512 个块，并单独保留当前未完成的块。MoE 按专家聚合输入行，再把结果映射回原来的 token 顺序。
4. **交接递推状态。** 预填充使用原生 Metal GDN，每八行求解一次下三角系统，最后不足八行的部分单独处理。生成和 MTP 验证从相同布局的 FP32 状态继续执行自研 Metal 内核。生成阶段单独记录计算图，避免误用预填充路径。

预填充的 GDN 分块由 Metal 内核固定，不受首次请求长度或 `MLX_GATED_DELTA_CHUNK` 影响。回归测试使用 MLX 参考实现逐元素比较 FP16 输出和 FP32 状态。前缀缓存沿用原有布局。

### Decode · 从草稿到已确认的输出

| 步骤 | Gabbro 做了什么 | 要观察的代价 |
| --- | --- | --- |
| 提议 | MTP 生成候选，也可从提示词中寻找重复片段。调度器根据耗时调整提议深度 | 草稿耗时、每轮候选数 |
| 验证 | 目标模型对候选做完整词表验证。C++ 按窗口宽度回放计算图，减少重复构图 | 验证耗时、图回放次数 |
| 超连接 | 无适配器时，目标模型在 1 至 4 行窗口内分两次调度完成归一化、量化投影和流混合 | 每层调度次数、临时缓冲区 |
| 路由 | 在同一 SIMD 组内完成 256 个专家的 softmax、前 8 名选择和权重归一化。相同 FP16 概率按专家编号决定顺序 | 专家 ID、归一化权重 |
| 计算专家 | 同一窗口内命中相同专家的输入可共用一次 3-bit Gate/Up 权重解包，各自累加。共享专家也能复用投影权重 | 重复读取和解包量 |
| 接受与回滚 | GDN 在一次 Metal 调度中递推 2 至 4 步，保留每一步的 FP32 状态。只提交已接受的前缀，拒绝的部分可以回退 | 实际接受数、状态一致性 |
| 追加长上下文 | 已处理 16,384 个 token 后，按 128 行扩展 K、V 和 QSA 索引存储。注意力只读取有效区间 | 扩容次数和内存峰值 |

[生成循环](src/gabbro/cpp/decode.h)在预填充结束后将 Metal 缓冲区缓存上限设为 1,280 MiB 与当前剩余预算中的较小值。缓存按需占用内存，请求结束或取消时恢复原上限。[原生执行器](kernels/include/gabbro/commands.h)按依赖顺序编码，在算子边界检查已提交的计算数量。命令完成前，内存池不会复用仍被引用的张量缓冲区。

[HC 融合内核](src/gabbro/cpp/hc_decode.h)的浮点运算顺序与旧路径不同，同一提示可能产生不同的续写。前缀缓存按版本隔离。验证 MTP 时，使用同一构建的逐 token 生成作为参考，逐值检查各验证窗口的完整 logits。

### CPU、GPU 和 ANE 如何分工

CPU 负责请求调度、分词、预取和计算图组织。GPU 承担目标模型推理与验证。Qwen4 的 MTP 草稿路径可将 `mtp.fc_embedding` 投影交给 ANE，通过 IOSurface 传递数据。下方实测使用 `--ane prompt`，只把提示词侧的这项投影交给 ANE。

ANE 使用系统私有接口。加载时会对照 GPU 检查投影误差，系统升级后若编译或检查失败，可用原生入口的 `--ane off` 排查。判断请求是否真的使用了 ANE，要看 `ane_calls` 和 `ane_prompt_rows`。最后一段提示词的草稿计算可能发生在首 token 之后。

## 实测与解读

以下为硬件收敛提交 [728284a0](https://github.com/Ryuchen/Gabbro/commit/728284a0) 的本机回归记录。Qwen4-35B-A3B-oQ3e-mtp 已加载，单请求串行执行，温度为 0，MTP 深度为 3，关闭自适应深度和前缀复用。每行是一条请求，保留运行顺序。权重、内核和热点行可跨请求驻留。

| 输入 / 输出 token | Prefill tok/s | 首 token 秒 | Decode tok/s | 草稿接受 / 提议 | MLX 峰值 GiB | 进程归因能耗 J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 / 24 | 570.09 | 7.18 | 11.85 | 11 / 35 | 17.84 | 5.16 |
| 512 / 32 | 572.84 | 0.89 | 42.52 | 22 / 24 | 17.50 | 0.39 |
| 1024 / 128 | 653.88 | 1.57 | 40.00 | 81 / 134 | 17.74 | 1.78 |
| 512 / 128 | 616.00 | 0.83 | 59.28 | 90 / 108 | 17.50 | 1.49 |
| 2048 / 64 | 715.95 | 2.86 | 45.79 | 42 / 62 | 17.79 | 1.97 |
| 512 / 128 | 660.83 | 0.77 | 24.81 | 46 / 240 | 17.50 | 2.15 |
| 4096 / 128 | 659.56 | 6.21 | 34.92 | 76 / 151 | 17.84 | 4.31 |

**为什么同样是 512 输入、128 输出，生成速度相差一倍多？** 两条提示词内容不同。较快的一条接受了 83% 的候选，验证累计耗时 1.89 秒。另一条只接受了 19%，验证累计耗时 4.45 秒。比较 Decode 优化时，需要固定输入 token，并同时检查提议数、接受数和验证耗时。单次数据无法独立证明某项优化的收益。

这 7 条请求共生成 632 个 token，所有 ID 均与留存的参考序列一致。检查覆盖这些样本，不能推断所有输入的中间张量都逐位相同。

- **计时** 从语言模型推理开始，客户端看到的延迟还包括连接、分词和可能的媒体处理。
- **内存** 取自 `mlx_peak_bytes`。进程占用另看 `footprint_end_bytes`，两者可能重叠，不能相加。
- **能耗** 由 `process_energy_nj` 换算为焦耳，反映 macOS 对进程的归因，整机用电需要单独测量。

## 验证改动

只检查脚本和多语言页面时运行 `make check-fast`，无需 SDK 和模型。准备好[Qwen4 测试权重](docs/TESTING.md)和独立对照用的 MLX 0.32.5 SDK 后，可一次运行完整回归。

```sh
make check-all MLX_SDK=/path/to/mlx-sdk MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp
```

- **服务回归** `make check MODEL=/path/to/model` 覆盖 CLI、鉴权、HTTP 与 HTTPS、管理页、内置基准语料和缓存。使用同一个 `MODEL` 目录，另测不兼容架构的拒绝和过滤行为。
- **内核回归** `make check-kernels MODEL=/path/to/model` 检查硬件匹配、GDN 输出和回滚状态。此次使用真实权重检查了 40 层的路由和量化矩阵计算，2、3、4 行窗口的目标 logits 均与参考路径一致。
- **性能对照** 固定模型、输入 ID、分块、采样和 MTP 策略，分开报告冷启动、预热后和前缀命中结果。先对齐输出 ID，再比较速度、内存、磁盘读写与能耗。更多细节见[本机验证](docs/TESTING.md)。

## 源码导航

| 我要查什么 | 从这里开始 |
| --- | --- |
| 服务入口、CLI、接口 | [main.cpp](src/gabbro/cpp/main.cpp) · [cli](src/gabbro/cpp/cli) · [api.h](src/gabbro/cpp/api.h) |
| Qwen4 MoE 推理 | [Rattle 执行计划](engine/layers) · [算子](engine/kernels) · [构建与验证](docs/TESTING.md#rattle-生成代码) |
| 模型加载、前缀和注意力 | [weights.h](src/gabbro/cpp/weights.h) · [prefix.h](src/gabbro/cpp/prefix.h) · [qsa.h](src/gabbro/cpp/qsa.h) |
| 草稿、验证与回滚 | [decode.h](src/gabbro/cpp/decode.h) · [proposals.h](src/gabbro/cpp/proposals.h) · [verify.h](src/gabbro/cpp/verify.h) · [gdn.h](src/gabbro/cpp/gdn.h) |
| Metal 内核与 ANE 桥接 | [编译清单](src/gabbro/build-quant) · [Metal](src/gabbro/metal) · [ANE](kernels/quant_matmul/csrc/ane) |
| 管理页和评测 | [WebUI](web) · [语料与数据集](data) · [指标采集](src/gabbro/cpp/activity.h) |

## 项目沿革与许可

Gabbro 从 [oMLX](https://github.com/jundot/omlx) 的原生分支演进而来，现独立维护。Qwen4 的部分设计参考了 [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX)。历史版本的实验开关、功能范围和测速条件见[累计研究记录](README.zh.md)与[项目历史](HISTORY.md)，当前构建以 `develop` 为准。

[维护指南](docs/CONTRIBUTING.md) · [Apache License 2.0](LICENSE) · [版权与归属](NOTICE) · [第三方组件](third_party)
