# Gabbro · 原生推理开发史

> 以下为更名前的历史记录，文中的发行包、目录和命令仅适用于当时的版本。当前入口见[首页](README.md)。

# oMLX Native · 在 M1 Max 上运行本地大模型

[下载 v0.8.7r4](https://github.com/Ryuchen/Gabbro/releases/tag/v0.8.7r4) · [累计改动与实测](README.zh.md) · [原生服务手册](src/gabbro/README.md) · [接口覆盖表](src/gabbro/routes.csv) · [上游 oMLX](https://github.com/jundot/omlx)

这是 [Ryuchen/omlx](https://github.com/Ryuchen/Gabbro) 的原生推理分支。它把 Qwen4 的模型加载、分词、预填充、逐 token 生成、缓存和 HTTP 服务放在同一个 C++20 进程中，用 MLX 和 Metal 执行模型计算。你可以直接在浏览器里聊天，也可以把现有客户端指向本机的 OpenAI 兼容接口。

项目围绕一台 **Mac Studio · M1 Max · 64 GiB 统一内存** 开发，优先解决单请求的首 token 延迟和持续生成速度。为此，基准同时记录 CPU 时间、内存、磁盘读写和进程能耗，并逐个比较生成的 token ID。

> **版本说明**　发布包 `v0.8.7r4` 包含 [PR #3](https://github.com/Ryuchen/Gabbro/pull/3) 的验证内核、缓存和性能统计更新。执行 `./local/m1max/omlx --version` 可检查版本，包内的 `REVISION` 记录了对应的源码提交。

## 阅读路线

| 想了解什么 | 直接阅读 |
|---|---|
| 安装和使用 | [独立包启动](#从独立包开始) · [服务能力与边界](#服务能力与边界) · [本机结果](#本机结果) |
| 推理为什么慢 | [模型和请求路径](#study-1) · [分块与 GPU 剖析](#study-2) · [解码与语言开销](#study-3) |
| 哪些方案做过但没有采用 | [三端协同与 INT8](#study-4) · [数值分叉排查](#study-5) · [长上下文和动态词表](#study-6) |
| 现在交付了什么 | [原生服务与版本演进](#study-7) · [r4 性能和资源](#study-8) · [复核方法](#study-9) |

## 选一个入口

| 目标 | 入口 | 适用范围 |
|---|---|---|
| 在本机运行原生服务 | [独立包](https://github.com/Ryuchen/Gabbro/releases/tag/v0.8.7r4) | Apple Silicon，预编译包要求 macOS 27.2 或更新版本。运行时无需 Python |
| 研究单请求推理、修改 Metal 内核 | [原生源码](src/gabbro/) 和 [构建说明](README.zh.md#从源码构建) | 重点验证 Qwen4-35B-A3B-oQ3e-mtp。专用优化按设备和权重布局启用 |
| 使用更多模型架构、连续批处理或通用服务器 | [保留的 Python 实现](omlx/) 和 [上游中文指南](https://github.com/Ryuchen/Gabbro/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/README.zh.md) | 使用独立的 Python 环境。它与原生服务有不同的命令入口、模型覆盖和调度方式 |

原生服务一次生成一个请求，同一进程只保留一个活跃模型。库中仍有上游 Python 代码、Web 模板和 macOS 应用。启动哪个入口决定实际使用的引擎。

## 从独立包开始

1. 下载同一 Release 中的 `omlx-native-0.8.7r4-macos-arm64.zip` 和同名 `.sha256` 文件，在新目录校验并解压，避免覆盖已有配置。该包本地签名，未经 Apple 公证。
2. 准备 MLX 格式的模型。把各个模型单独放进一个子目录，例如 `~/models/Qwen3-0.6B-4bit/`。压缩包不含语言模型权重。
3. 在解压出的 `Qwen4-Native` 目录启动前台服务。下面的 `--model-dir` 指向所有模型的父目录。

```sh
shasum -a 256 -c omlx-native-0.8.7r4-macos-arm64.zip.sha256
unzip omlx-native-0.8.7r4-macos-arm64.zip
cd Qwen4-Native
./local/m1max/omlx serve --model-dir "$HOME/models" --port 18092
```

打开 [控制台](http://127.0.0.1:18092/admin) 或 [聊天页面](http://127.0.0.1:18092/admin/chat)。在另一终端先列出模型，再将示例中的模型名替换为服务返回的 ID。

```sh
curl -fsS http://127.0.0.1:18092/v1/models

curl -fsS http://127.0.0.1:18092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B-4bit","messages":[{"role":"user","content":"用两句话解释什么是 KV 缓存。"}],"temperature":0,"max_tokens":96}'
```

示例只供可信本机使用。若启用鉴权，请为请求配置 Bearer 密钥。按 Ctrl-C 停止前台服务。项目入口默认把设置保存在 `.dev/cpp/home/.omlx`，不会替换 Homebrew 安装。使用裸命令 `omlx` 前，可用 `command -v omlx` 确认它指向哪套程序。

## 一次请求经过哪些优化

| 阶段 | 原生实现 | 解决的问题 |
|---|---|---|
| 读取模型 | 映射 SSD 上的 PLE 表，CPU 提前取行，统一内存缓存热点行 | 减少重复读取，让取数与首层计算重叠 |
| 处理提示词 | 可调分块，QSA 稀疏注意力，按专家分组的量化矩阵乘法 | 控制长提示的临时内存和无效计算 |
| 产生草稿 | MTP 自适应深度、提示词续写查找、草稿候选词表，可选 ANE 投影 | 缩短提出候选 token 的时间 |
| 验证草稿 | C++ 计算图回放，GDN 多步递推，共享专家与路由专家跨 token 复用权重 | 减少 GPU 调度和重复解包，目标模型保留完整词表验证 |
| 接受或回滚 | 保留逐步 FP32 状态，按接受长度恢复上下文，长序列分块追加 KV 和索引 | 草稿被拒绝后，下一步仍读取正确的前缀 |
| 重复请求 | 按前缀查找不可变快照，按容量回收，支持部分 SSD 缓存场景 | 分开衡量第一次处理和后续复用的成本 |

### 本机结果

下表比较同一台 M1 Max 上，加入 **3-bit 路由专家配对与长上下文缓存** 前后的构建。基线已包含 GDN 和共享专家优化。两行使用不同的验证深度与缓存配置，只能横向比较。

| 单请求负载 | 基线 Decode | 最终 Decode | 变化 | 进程能耗 |
|---|---:|---:|---:|---:|
| 512 至 8192 token，关闭前缀缓存，深度 2 | 46.42 tok/s | 45.98 tok/s | −0.96% | 17.80 → 17.45 J / 四次请求 |
| 16,896 token，完整前缀命中，深度 3 | 21.81 tok/s | 23.87 tok/s | +9.44% | 9.19 → 6.40 J / 请求 |

长提示复用时看到了收益，短中提示没有稳定加速。最终构建在上述测试中生成的 1,792 个正式输出 token 与同配置基线一致。能耗来自 macOS 进程计数器，不能推算整机省电比例。另见[各阶段对照、回退结果和验证方法](README.zh.md)。

## 服务能力与边界

- **模型**　实测 Qwen4-35B-A3B-oQ3e-mtp 与 Qwen3-0.6B-4bit。前者文本输入与输出合计上限为 65,536 token，稠密路径为 16,384。具体上限还受模型与配置限制。Qwen4 的专用内核依赖特定量化布局。
- **接口**　提供 Chat Completions、Completions、Responses、Messages、分词、流式输出、工具调用和部分结构化输出。视觉、语音、向量与重排各有模型和语义限制，详见[接口范围](src/gabbro/README.md#接口范围)。
- **管理**　复用上游 WebUI 模板与资源，支持模型管理、缓存、用量、日志、基准测试和原生参数。CLI 覆盖服务、诊断、启动器和部分集群检查。多机推理和连续批处理尚未完整迁移。
- **硬件**　GPU 承担目标模型推理和验证。ANE 只参与特定草稿投影，依赖 Apple 私有接口。CPU 负责调度、分词和取数等工作。没有把整个模型统一转换为 INT8。

<a id="study-1"></a>

## 为什么从分块一直做到原生服务

最初的问题很具体。同一台 Mac 上，一个人问一道题，为什么输入越长，等到第一个字的时间越久？为什么有时首字更早，整段回答却更晚完成？这些问题决定了本项目的测试方式。固定一条请求，分别测提示处理、草稿生成、目标验证和整段耗时，再核对输出。

研究经历了三个阶段。先在上游 Python 引擎里改变一个算子或一次调度，找到会影响整条请求的部分。随后把构图和生成循环迁到 C++，让原生服务可以独立运行。最后把同样的测量和数值检查放回服务，验证控制台、API 和实际发布包走的是哪条路径。

**如何读下面的数据**　D1 到 D33 是研发轮次，包含许多没有进入发行版的方案。D34 到 D39 是原生版的六项独立改动。各表内有各自的对照，不能跨表累计百分比。除另有说明，机器为 Mac Studio，M1 Max，10 核 CPU、24 核 GPU、64 GiB 统一内存。主模型为 MLX 格式的 Qwen4-35B-A3B-oQ3e-mtp，使用混合量化权重、FP16 激活和 SSD 映射的 PLE。

### 先看模型每一步在做什么

这份检查点有 40 个主干层。每四层包含三个 Gated Delta Network（GDN）层和一个带稀疏选块的注意力层，共 30 个循环状态和 10 组注意力历史。每层还有稀疏专家网络，从 256 个路由专家中选择 8 个，并计算共享专家。因此，连续输入一段文字与验证几个候选 token，面对的是很不同的矩阵形状和存储开销。

```mermaid
flowchart TD
    A["文本或消息"] --> B["分词与前缀查找"]
    B --> C["恢复匹配的检查点"]
    B --> D["读取尚未处理的输入"]
    C --> E["分块 Prefill"]
    D --> E
    F["CPU 预取 PLE 行与热点缓存"] --> E
    E --> G["目标模型产生首 token"]
    G --> H["决定本轮草稿深度"]
    H --> I["MTP 草稿或原文续写候选"]
    H --> J["深度为零时直接解码"]
    I --> K["GPU 全词表验证"]
    K --> L["提交接受的前缀并恢复其余状态"]
    J --> M["输出 token"]
    L --> M
    M -->|"继续生成"| H
```

一次验证窗口通常包含当前 token 和 1 到 3 个草稿。假设候选为 A、B、C，目标模型同意 A、B，在第三处选择 D，客户端应收到 A、B、D。下一轮必须从保留了 A、B 的状态继续，并将 D 作为下一次输入。如果只把文字换成 D，却让缓存保留了 C 的影响，后续内容仍会出错。这个例子解释了为什么本项目同时检查 token、GDN 状态、卷积窗口和 KV 有效长度。

<a id="study-2"></a>

## 第一阶段 · 找到真正影响首 token 的算子

### 分块扫描

早期在上游 `5872dbca` 上，固定 Python 代码输入、贪心生成 64 个 token，关闭前缀复用。共发出 56 次请求，去掉预热保留 42 次，逐次核对实际分块和输入哈希。下面摘录同轮中位数，内存列为 MLX 分配峰值的最大值。

| 输入 token | 分块 | Prefill tok/s | 首 token 秒 | Decode tok/s | MLX GiB |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 650.0 | 6.301 | 57.0 | 18.45 |
| 8,192 | 512 | 482.3 | 16.987 | 65.6 | 18.13 |
| 8,192 | 1,024 | 554.6 | 14.770 | 65.7 | 18.29 |
| 8,192 | 2,048 | 606.7 | 13.504 | 69.7 | 18.50 |
| 8,192 | 4,096 | 610.1 | 13.426 | 65.8 | 18.73 |
| 8,192 | 8,192 | 640.7 | 12.787 | 64.4 | 19.45 |
| 16,384 | 4,096 | 616.2 | 26.588 | 84.4 | 19.09 |
| 16,384 | 8,192 | 598.5 | 27.375 | 83.8 | 20.12 |

8K 输入把分块从 512 提到 8192，少等了 4.20 秒，峰值多用了 1.32 GiB。换成 16K 输入，8192 分块反而慢于 4096。后来原生引擎保留了分块配置，允许 32 至 8192，默认 1024，速度优先模式将默认值提高到至少 2048。早期扫描不能直接当作 r4 的最优参数表。

### Metal 时间线与五项对照

测量时将命令缓冲区的 GPU 执行区间取并集，另外标记提交前等待和没有本进程 GPU 工作的空档。一次 1,025 token 英文续写中，Prefill 覆盖率为 92.93%，Decode 为 87.73%。设备探针只提供阶段边界时间戳，无法直接测出每个计算单元驻留多少 SIMD 组。下列线程组选择依据实际耗时。

| 研究项 | 改了什么 | 同轮观察与取舍 |
|---|---|---|
| 3-bit 专家解包 | 对每组 64 个权重测试六种等价点积写法 | 宽度 2048 的向量掩码版本从 1.271 降到 1.201 ms，宽度 512 却从 0.853 升到 0.867 ms。分别研究 Gate/Up 与 Down |
| QSA 稀疏注意力 | 跳过完全被遮挡的块，K、V 按行写入线程组内存，读取时调整步长 | 避免逐元素转置，保留因果掩码和计算次序 |
| 量化矩阵乘法 | 比较 5、6、8-bit 投影，单独调整 8-bit 大矩阵的启用范围 | 8K 代码输入中有 76 个投影切换实现。小矩阵没有沿用相同阈值 |
| Hyper Connection | 扫描 1 至 4 行、每个 SIMD 组的输出数、线程组大小 | 某个独立内核更快的配置让英文生成从 66.55 降到 66.20 tok/s，未采用 |
| CPU 提交 | 调整 Metal 命令缓冲区的操作数和内存上限，分开记录排队与执行 | 合并提交能改变空档分布，仍需按整条请求重新验收 |

QSA 与量化投影两项合并后，同轮 8K 预填充从 **698.1 提到 729.7 tok/s**，首 token 从 11.7354 降至 11.2271 秒。Decode 从 65.5 变为 65.3 tok/s。由此开始单独处理生成阶段。

<a id="study-3"></a>

## 第二阶段 · 从单个 Metal 内核到 C++ Decode Loop

### 解码前十轮研究

| 轮次 | 实验与结论 |
|---|---|
| D1 | 固定 MTP 深度，隔离专家路由成本。1,025 token 英文续写、深度 1 时，独立 Top-K 让中位生成速度从 67.75 提升到 70.45 tok/s |
| D2 | 让同一行的 Gate/Up 工作组共享 Top-8 索引和分数。对命中布局的 5、6、8-bit 小矩阵，在 2 至 4 行验证窗口复用解包结果 |
| D3 | ContextCopy 从输入寻找可复用的连续文本，试验 7 或 15 个候选组成的 8 或 16 行窗口。改名和复制任务容易命中，普通续写收益波动大。现版原文查找受 MTP 深度上限约束 |
| D4 | 将 Top-K 进一步打包。17 组同输入同输出对照中快了 13 组，但各组中位提升不足 1%，没有仅凭胜出次数替换原路径 |
| D5 | 从两类真实续写截取 40 层专家输入、路由和中间输出，逐层回放 3-bit 内核。局部缩短 4.4% 至 6.8%，整段代码和英文生成分别提高 2.2% 和 0.8% |
| D6 | 复现连续慢周期。对比短时八线程负载、相同总计算量和推理线程优先级，观察 GPU 执行、提交与等待如何一起变慢 |
| D7 | 采样 CPython、MLX 绑定、原生库及驱动开销，用 Rust 动态库替换部分分发与缓存检查 |
| D8 | 让 C++ 批量构建 MLX 图，按验证宽度回放，使用 C++20 协程处理生成循环和回交边界 |
| D9 | 同时评估 GDN、四路 Hyper Connection 和 MoE Router 融合，检查组合后的回放、接受率与输出。以 C++ 构图与协程为基线，混合位宽投影和 GDN 融合让代码续写从 69.90 提至 71.95 tok/s |
| D10 | 扫描线程组、整段 16K 预填和 M1 专用 3-bit 权重布局。整段预填两轮平均提早 0.65 秒，峰值多用约 1.41 GiB |

**为什么没有把模型转成另一种 3-bit 文件？** 一个实验把每个 SIMD 组所需的 192 字节拆成连续的 128 字节低位和 64 字节高位。保留原始整数、比例、偏置与累加顺序，40 层均通过逆重排。但其余窗口仍需要原布局，同时保留两套数据多占 11.25 GiB。最终优先在原布局上复用每次解包的结果。

### Python、Rust 和 C++ 的成本分别在哪里

在固定深度 1 的采样中，CPython 运行时及内置函数占推理线程运行状态样本的 31.2%，MLX 原生库占 20.9%，MLX Python 绑定占 8.2%。这里的分母是线程样本，不能把 31.2% 直接解释成可以消除的请求耗时。

Rust 原型保留 CPython、GIL 和相同的 MLX/Metal 后端，只接管常见行数的内核分发和模块缓存命中检查。12 对中有 7 对更快，12 对的进程指令数中位数都更低。保留慢请求后，合并生成吞吐从 68.63 变为 65.58 tok/s。这项试验无法给两种完整原生引擎排名。

随后在累计优化版上接入 C++ 计算图回放和生成协程。自适应 MTP 对照每版 16 个请求、4,096 个输出 token。它说明了为什么我们保留 C++ 路径，也说明了整段加速为何小于 CPU 时间的降幅。

| D33 对照 | 批量构图与协程接入前 | 接入后 |
|---|---:|---:|
| 每个验证周期的推理线程 CPU 时间 | 14.783 ms | 11.737 ms |
| 每个验证周期的实际经过时间 | 27.675 ms | 27.071 ms |
| 全部请求合并 Decode | 66.077 tok/s | 67.696 tok/s |
| 512 token 输入的 Decode 中位数 | 68.55 tok/s | 71.40 tok/s |
| 8192 token 输入的 Decode 中位数 | 63.85 tok/s | 63.05 tok/s |

这时外围仍有 Python。后续才将模型加载、分词、采样、请求生命周期、视觉编码、管理接口和 CLI 一并迁入原生服务。今天的 [graph.h](src/gabbro/cpp/graph.h) 只记录可按形状复用的部分，位置相关注意力和 PLE 数据保持动态。

<a id="study-4"></a>

## 第三阶段 · 让 CPU、GPU 和 ANE 分工

Apple 的神经网络加速器称为 Apple Neural Engine（ANE），也就是这里的 NPU。三端共享统一内存，但每次拆分仍可能引入张量布局转换、同步和结果拼接。我们先把同一层拆开，再检查哪个环节值得搬到另一种处理器。

### 从 GDN 的四个投影开始

第一个 GDN 层的 QKV、Z、B、A 投影分别输出 8192、4096、32、32 个通道。QKV 和 Z 有共同输入，可以同时计算。后面的卷积、门控和递推需要等待相应结果。把完整层按序分给不同处理器，下一层仍然要等上一层完成，于是实验重点放在同层分支。

| 轮次 | 试过的分工 | 实测后的决定 |
|---|---|---|
| D11 | 每满 2048 行，把 Z 门控交给 ANE，GPU 同时算 QKV。零散尾部留在 GPU | 用于评估同层并行。后续逐层检查发现目标模型投影可能改变输出 |
| D12 | GPU 使用 affine Q8，ANE 使用 INT8 权重，再单独测试激活量化 | 2K 和 8K 的速度变化方向相反。只用 8 位权重时各自的 16-token 短续写一致，量化激活后部分输出变化 |
| D13 | CPU 计算 QKV 的前 1024 个通道，GPU 处理其余 7168 个，ANE 处理 Z，最后拼接 | 分别测每个分支、同步和拼接，并用相同输入重放，区分本层局部误差与前层累计误差 |
| D14 | 改变流水线分块、CPU 任务份数、BNNS 线程参数及 QoS | 这台 M1 Max 有两组各 4 个性能核以及 2 个能效核。实验可调整调度提示和工作量，未证明能锁定物理核心 |
| D15–D16 | 盘点原始权重，区分重新量化全部投影与仅降低原 FP16 部分。保留已有低位权重，再测动态 INT8 激活和整数点积 | 转换与同步开销抵消了局部收益，发行版保留混合位宽、FP16 激活和 FP32 循环状态 |
| D17–D18 | 用内置题目和自由续写找反例，再测试异步任务队列、双缓冲、按簇规划、动态微批和 NEON | 进入逐层复核。确认各设备都能执行任务之后，继续检查它们是否让结果更快、更稳定 |

**INT8 的代价。** 仅降低原 FP16 精度的实验保留了 706 个已量化投影的原始权重、比例与偏置，其中 Q3、Q4、Q5、Q6、Q8 分别有 80、17、124、182、303 个。41 个 FP16 路由投影使用 8 位权重。CPU 测试了 4×4 NEON SDOT 与 INT32 累加。整数核能精确复现整数参考，但量化本身仍引入误差。独立主干贪心实验里，1024 token 首字单次从 1.404 秒变为 25.188 秒，64 token 代码生成中位数从 61.84 降到 14.24 tok/s。这条路径含额外转换和检查，没有运行完整服务的 MTP 循环。

**双缓冲能否隐藏等待？** 实验轮换两套 ANE 模型与缓冲，最多保留两个未收回的块。按剩余行数在 2048、1024、512 之间选择，余下的交给 GPU。这里的微批来自同一个请求。下表使用第 0 层真实权重和合成激活，只计 QKV 与 Z 投影、转换、拼接和调度。

| 投影路径 | 4,608 行 | 3,583 行 |
|---|---:|---:|
| 原生融合，CPU 分 8 份 | 43.90 ms | 27.91 ms |
| 按性能核簇规划，分 4 份 | 39.90 ms | 28.96 ms |
| GPU 与 ANE 分队列提交 | 65.35 ms | 36.82 ms |
| 双缓冲与动态微批 | 63.15 ms | 40.77 ms |
| 再加入 NEON INT8 | 49.58 ms | 34.90 ms |

### 发行版的 ANE 究竟算什么

最终将 ANE 的工作移到 MTP 草稿模型的一处输入投影 `mtp.fc_embedding`。启动时准备原权重的 FP16 投影，支持 32 和 128 行的 IOSurface 分块，使用 129 行输入与 GPU 对照。编译失败或相对 L2 误差超过 1% 会报错。依赖 Apple 私有接口，系统版本会影响兼容性。

| 模式 | 执行范围 | 如何理解 |
|---|---|---|
| `off` | 关闭 ANE 草稿投影 | 可作为 CPU 与 GPU 路径的对照 |
| `prompt` | 仅处理来自提示的草稿输入行，M1 Max 默认配置 | 最后一段草稿计算可能发生在首 token 之后，不能把这些行都算成首字之前的工作 |
| `on` | 也处理生成阶段的草稿投影 | 早期原生同机对照中，动态 MTP 的 Decode 比关闭 ANE 低 5.95% |

同一轮中，`prompt` 的 Decode 与关闭 ANE 相差 −0.62%，进程归因能耗低 7.49%，没有确认首 token 加速。当前目标模型仍由 GPU 验证。温度采样、约束、分数调整和关闭 MTP 的请求可能没有 ANE 调用。查看 [ANE 实现](src/gabbro/cpp/ane.h) 与 [调优逻辑](src/gabbro/cpp/ane_tuning.h)，或在控制台对照 `ane_calls`、`ane_prompt_rows`、`ane_decode_rows` 和 `ane_wall_ms`。

<a id="study-5"></a>

## 第四阶段 · 找到输出为什么分叉

### 答案相同也要检查中间状态

D17 取了 80 道 CMMLU、70 道 MMLU、50 道 ARC Challenge 和 10 道长题。从这批记录看，基线和实验版都答对 161 道，完整响应相同的有 208 道。两道长题各有一方作答正确。只看总分，恰好看不见这两次变化。

D18 随后选出两道长题和六次 4K 续写，逐一寻找首次不同的输出 ID。下表均从 1 开始计 token，层号从 0 开始。八条是已知反例，不能用于估算整体分叉率。

| 反例 | 最早可观察差异 | 怎么定位 |
|---|---|---|
| MMLU 源序号 3317、3377 | 第一枚输出就分别由 32 变为 760、35 变为 34 | 只保留 CPU 的 QKV 分片也能复现两题。只保留 ANE 的 Z 投影时两题均未分叉 |
| 三次 4K Python 续写 | 第 96、3、2 枚输出 | 取消 CPU 分片后仍可能分叉。逐层以同输入计算完整 GPU 参考，再替换有差异的投影 |
| 三次 4K 英文续写 | 第 17、20、56 枚输出 | 同时观察局部投影和累计隐状态，确认单看 Z 投影误差大小无法预测最终选择 |

在两道长题上，CPU 分片的局部 RMS 误差中位数为 0.000338，ANE 的 Z 投影为 0.009043。第一道题完整隐状态的误差从第 0 层的 0.000144 增至第 39 层的 0.38436。逐层 GPU 重算能恢复八个反例的输出，但代价很高，因此只作诊断。

### D19–D22 的两个舍入问题

**案例一，答案在第 94 个 token 分开，状态在第 15 个就变了。** 512 token 英文输入上，旧版固定 MTP 深度 1 和 2 的输出在第 94 个 token 首次不同。回看 40 层，在第 15 个 token 的第 28 层就观察到 32,717 个循环状态元素不同，最大绝对误差只有 5.51 × 10⁻⁷。该层输入与卷积结果一致，问题缩小到 GDN 衰减计算。

在 M1 的 FP16 验证和回放路径中，调整 softplus 的指数和 log1p 运算精度，保留最后的 FP32 指数。固定 `A_log` 与 `dt_bias` 为零，遍历 63,488 个有限 FP16 输入，不同值从 379 个降到 0 个。同一英文样本复核 4,400 组层输出，最大绝对误差为 0。这个测试限定了权重和输入，不能代替所有模型的正确性证明。

**案例二，16K 整段与两段预填。** 把前 16,383 行一次处理，与 8192 加 8191 行的参考比较。第 0 层 GDN 的 Q、K、V、Z 相同，A、B 门控已经不同。只拆 GDN 门控后，首次可见差异移到第 0 层 MoE 的第 11,480 行。再拆共享专家门控，40 层的 160 个检查点才全部相同。

D20 还测试过成对采样和减少 Metal 提交。D21 按门控矩阵分别分块，代码输入首字提前 1.23 秒，英文却延后 3.40 秒。D22 的确定性门控内核缩短了 36.01% 的独立回放时间，但绝对值只有 14.80 毫秒，约占当时整段预填的 0.07%。这些数字决定了哪些修复值得进入主路径。

原生迁移后又对 [HC 的提示矩阵舍入](https://github.com/Ryuchen/Gabbro/commit/a8e4a075) 和 [预热后的 GDN 递推](https://github.com/Ryuchen/Gabbro/commit/545d0e96) 分别修复。r4 在首次验证时使用独立数据比对输出和 FP32 检查点。若 MLX 采用不同的舍入路径，继续使用逐步验证。

<a id="study-6"></a>

## 第五阶段 · 让长提示少搬数据，让草稿更划算

### D23–D31 的两条线索

长上下文里，处理输入时要选出相关历史，生成时又要一遍遍访问这些历史。我们分别测量了选块、读盘、权重访问和验证成本。

| 轮次 | 具体工作 | 观测结果 |
|---|---|---|
| D23 | 剖析 16K Prefill，直接读取被选中的 QSA 块，减少中间搬运 | 两种输入、四组配对中三组首字更早，平均从 24.330 降至 23.338 秒。平均 Decode 略降 |
| D24 | 在 SSD 上按需提交 PLE 读取，让 CPU 预取与首层计算重叠，再为反复使用的行建立统一内存热点缓存 | 两条 16K 输入从 24.431 到 24.214 秒。热点组读盘均值从 13.76 降至 0.02 MiB，原组一次约 55 MiB 的读取影响很大 |
| D25 | 合并长输入的稀疏直读和短代码的 MTP 深度控制，开始同时跟踪 CPU、Metal、内存、I/O 与请求耗时 | 分开记录首次填充和预热后的请求，避免把文件缓存变热算入算法收益 |
| D26 | 拆分短验证窗口的 QSA 选块，单独回放 MoE 和选块路径 | 固定深度 1 的 8K 英文从 53.85 到 56.90 tok/s。切回自适应后仅改变探测顺序，另一组从 53.40 降至 50.90 |
| D27 | 复现异常慢周期使深度估计失真的情况，重新测量候选深度，结合词表投影继续验证 | 8K 英文两次配对从 51.05 到 53.90 tok/s。8K Python 生成稍快，但完整请求多用约 275 ms |
| D28 | 成对读取 QSA 数据，QK 特征循环按 4 展开，维持掩码和累加顺序 | 8K 历史、1024 查询行的合成算子从 24.272 降至 21.534 ms。两条长输入的四组配对首字平均提早约 220 ms |
| D29 | 对 40 层真实路由统计相邻位置重合率、同排名命中和窗口去重，另测 GDN 与生成策略 | 短英文中位数从 72.45 升至 74.15 tok/s，整条请求中位数只减少 23 ms。专家重复率用于筛选后续工作 |
| D30 | 把 3-bit 解包、矩阵乘法和 SwiGLU 组合，比较完整 LM Head 与草稿部分词表 | 六段独立代码的 12 次请求里，仅 4 次触发部分词表。生成中位数提高，整条请求未稳定缩短 |
| D31 | 试验动态词表、按验证成本选深度和 Prefill 专用 MoE GEMM | 四段未参与调参的代码共 8 对，7 对生成更快。单换预填 GEMM 时，8K 英文提高 2.65%，Python 降低 1.41% |

**热点行、KV 和前缀快照是三类不同的数据。** [PLE](src/gabbro/cpp/weights.h) 从映射文件按 token 读取嵌入，最多缓存 131,072 个热点行。KV 和 QSA 索引随当前请求增长。[前缀快照](src/gabbro/cpp/prefix.h) 则保存可以跨请求恢复的整组状态，包括循环状态、卷积、注意力、草稿进度和尾部隐藏向量。即使关闭前缀缓存，模型、编译好的内核、热点行和系统文件缓存仍可能驻留。

### r4 实际怎样提出和验证草稿

[proposals.h](src/gabbro/cpp/proposals.h) 中的草稿词表、原文查找和成本调度解决三个不同问题。

1. **从哪里提出候选。** 贪心生成时，如果末尾 16 至 64 个 token 与原始提示匹配，可以直接提出其后内容。其他情况使用 MTP。原文查找命中和接受次数分别记入 `lookup_drafted` 和 `lookup_accepted`。
2. **计算多少词表行。** 目标词表有 248,320 行。草稿端根据近期表现选择前 65,536 或 81,920 行，并从近约 8192 个已知 ID 中补入最多 1024 个不同的高编号 ID。重用原 6-bit 权重、比例与偏置，命中情况变差时恢复完整草稿投影。目标模型一直计算完整词表。
3. **一次提几个。** 对 0 到 3 个草稿分别估算耗时，按各位置的条件接受率估算本轮可提交的 token 数。用预计产出除以预计耗时选择深度。每轮根据实测更新，定期重新探测。调整温度、惩罚、词表偏置或约束时可能跳过 MTP。
4. **接受多少。** 目标模型从左到右验证连续前缀。遇到首次不匹配就结束本轮，用目标预测继续。对照实验会固定深度，避免系统负载改变调度以后走入不同浮点路径。

举例来说，r4 长测每次提出 501 个草稿，只接受 86 个，接受率约 17.2%。即便每次验证本身更快，提得更深也未必节省总时间。吞吐、验证周期、接受率和单轮成本需要放在一起看。

### D32 与 D33 · 一次完整的上游对照

D32 在同一台机器分别启动上游 `5872dbca` 和当时的累计优化版 `f5c33e53`。来自内置基准的八条输入包括 Python、混合代码、英文和日文。每版两轮，按 A、B、B、A 顺序独立启动，第二组逆序。固定 8192 分块、贪心、自适应 MTP 上限 3、关闭前缀命中，每条正式生成 128 token。

| 历史 Python 引擎的同轮中位数 | 上游 | 当时的累计优化版 |
|---|---:|---:|
| 512 token Prefill | 537.75 tok/s | 550.80 tok/s |
| 512 token Decode | 60.50 tok/s | 67.70 tok/s |
| 8K Prefill | 644.65 tok/s | 748.45 tok/s |
| 8K 首 token | 12.711 s | 10.946 s |
| 8K Decode | 57.50 tok/s | 61.50 tok/s |
| 8K 完整请求 | 14.977 s | 13.051 s |

| 两轮总量或峰值 | 上游 | 当时的累计优化版 |
|---|---:|---:|
| 请求时间合计 | 96.730 s | 86.186 s |
| Metal 命令执行覆盖时间 | 88.892 s | 79.493 s |
| CPU 时间 | 30.266 s | 29.980 s |
| MLX 分配峰值 | 19.455 GiB | 19.454 GiB |
| 整机平均功率 | 59.314 W | 62.157 W |
| 整机电量 | 1.606 Wh | 1.503 Wh |
| 进程归因能耗 | 63.980 J | 64.405 J |

两轮累计版的 16 条输出都与另测的上游关闭 MTP 的贪心参考一致。开启自适应 MTP 的上游对照则有部分输出不同，后续路由和接受率也会随之变化。上表衡量实际走过的请求路径。整机平均功率上升，完成相同请求数的总电量却下降了 6.40%，原因是运行时间缩短。进程归因能耗甚至朝另一个方向变化。

D33 再加入 C++ 协程与构图回放，输出长度改为 256，合并 Decode 提高 2.45%。该轮整机电量从 2.006 降至 1.971 Wh，进程归因能耗从 113.516 降至 97.187 J。两轮的测量对象和工作量不同。**这些历史成绩不能当成今天原生发行版的速度，也不能把 r4 的进程焦耳数当作墙上电表读数。**

<a id="study-7"></a>

## 第六阶段 · 把实验变成可以安装的服务

### 六个独立提交与数值修复

参考 Rapid-MLX 的 Qwen4 设计后，把功能拆成六个可以分别回放的改动。下列链接指向 fork 的 `develop` 历史，可独立检查每一项引入了什么。

| 提交 | 负责的部分 | 需要守住的边界 |
|---|---|---|
| [D34 · GDN](https://github.com/Ryuchen/Gabbro/commit/577807c3) | 多位置验证与状态检查点 | 局部接受后恢复正确的递推状态和卷积历史 |
| [D35 · 原文查找](https://github.com/Ryuchen/Gabbro/commit/b7e62432) | 在不可变输入中找连续候选 | 限制查找范围和深度，候选仍由目标模型验证 |
| [D36 · MoE](https://github.com/Ryuchen/Gabbro/commit/fe159d88) | 按 256 个专家计数分组，逆映射和 top-8 归约融合 | 还原 token 与专家槽位的对应关系 |
| [D37 · HC](https://github.com/Ryuchen/Gabbro/commit/24e10e5b) | 四路归一化、混合、残差及兼容的 5/6-bit 投影打包 | 大提示矩阵保留分离投影，避免切换量化计算的舍入路径 |
| [D38 · 前缀复用](https://github.com/Ryuchen/Gabbro/commit/cbef4663) | 在有容量限制的前缀树中寻找最接近的快照 | 不从另一分支的长状态反推短循环状态 |
| [D39 · 64K](https://github.com/Ryuchen/Gabbro/commit/533824f2) | QSA 每四个位置形成一块，选择最多 512 个完整块并处理尾部 | 16K 起的长块预填采用基数选择，和 r4 的验证缓存分开生效 |

### C++ 服务迁移范围

| 能力 | 已经落地的工作 | 代码入口 |
|---|---|---|
| 模型与生成 | 解析 MLX 分片与量化布局、分词和聊天模板、采样、流式输出、停止条件、取消、上下文限制、单模型加载与切换 | [weights.h](src/gabbro/cpp/weights.h) · [tokenizer.h](src/gabbro/cpp/tokenizer.h) · [registry.h](src/gabbro/cpp/registry.h) |
| 客户端协议 | Chat Completions、Completions、Messages、Responses、工具选择与回传、部分 JSON Schema 约束、非流式 Chat 的 token 概率 | [protocols.h](src/gabbro/cpp/protocols.h) · [structured.h](src/gabbro/cpp/structured.h) · [tools.h](src/gabbro/cpp/tools.h) |
| 视觉与语音 | 图片编码与位置处理、macOS 语音合成、whisper.cpp 转写和部分实时音频事件 | [vision.h](src/gabbro/cpp/vision.h) · [media.mm](src/gabbro/cpp/media.mm) · [realtime.h](src/gabbro/cpp/realtime.h) |
| WebUI | 复用上游模板、字体和脚本，预渲染控制台与聊天界面。补齐登录、模型状态、原生参数、聊天速度、缓存命中与用量显示 | [页面构建](src/gabbro/build-web) · [原生脚本](src/gabbro/web/native.js) · [控制台](src/gabbro/cpp/console.h) |
| 本地管理 | 模型目录扫描、部分 LoRA、模型推荐、Hugging Face 与 ModelScope 列表、下载任务、活动查询、日志与用量聚合 | [catalogue.h](src/gabbro/cpp/catalogue.h) · [activity.h](src/gabbro/cpp/activity.h) · [usage.h](src/gabbro/cpp/usage.h) |
| 评测与诊断 | 五套吞吐语料、13 个非代码数据集、评测队列、逐题结果、ANE 对照、MTP 校准。代码题仍需独立执行环境 | [datasets.h](src/gabbro/cpp/datasets.h) · [accuracy.h](src/gabbro/cpp/accuracy.h) · [ane_tuning.h](src/gabbro/cpp/ane_tuning.h) |
| 集成与部署 | 本地 MCP 工具、搜索、API 密钥与会话、TLS、IPv4/IPv6、客户端启动器、托管安装识别、诊断和集群检查 | [integrations.h](src/gabbro/cpp/integrations.h) · [HTTP](src/gabbro/cpp/http.h) · [CLI](src/gabbro/cpp/cli/) |

[接口覆盖表](src/gabbro/routes.csv) 以固定上游版本为参照，列出 147 条部分覆盖、45 条未迁移的路由。原生向量接口读取末位置的归一化隐藏向量，重排以 Qwen4 对标签的条件概率评分。两者的语义与专门训练的检索模型有区别。工具、音频事件、集群命令和模型格式的具体限制写在[操作手册](src/gabbro/README.md)。

### 发布记录

| 版本 | 主要交付 |
|---|---|
| [0.8.7](https://github.com/Ryuchen/Gabbro/commit/55f529a9) | 原生 C++ 服务、MLX 与 Metal 运行文件、Apple Silicon 独立包。随后接入[上游 WebUI 与原生后台](https://github.com/Ryuchen/Gabbro/commit/80416f10) |
| [v0.8.7r2 · PR #1](https://github.com/Ryuchen/Gabbro/pull/1) | 合并六项推理改动和舍入修复，迁移 CLI、诊断、启动器与集群检查，区分前台、应用和 Homebrew 生命周期 |
| [v0.8.7r3 · PR #2](https://github.com/Ryuchen/Gabbro/pull/2) | 从可执行文件定位内置语料，修复独立配置目录或 Homebrew 安装下性能页返回 HTTP 400 和 Unknown corpus 的问题 |
| [v0.8.7r4 · PR #3](https://github.com/Ryuchen/Gabbro/pull/3) | 小窗口归一化、预计算常量、GDN 运行时对照、共享专家与路由专家复用、长上下文分块写入、性能和资源计数 |

<a id="study-8"></a>

## r4 的实测与回退记录

### 每个改动单独值多少

以下实验固定分块 1024、MTP 深度 2、单请求、贪心、关闭前缀命中。四条输入长度为 512、512、4096、8192 token。各预热输出 32 token，倒序各测 128 token。吞吐用总 token 数除以总时间，Decode 扣除每个请求的首 token 及其等待时间。CPU 和焦耳数都按四次请求折算。每批使用各自的起点。

| 独立批次 | Prefill tok/s | Decode tok/s | CPU 秒 | 进程 J | MLX 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| ① r3 | 510.17 | 37.43 | 12.83 | 26.89 | 17.98 |
| ① 首轮原生改进 | 601.95 | 41.92 | 11.96 | 20.68 | 17.95 |
| ② 融合前 | 651.52 | 45.20 | 12.32 | 15.08 | 17.95 |
| ② 多位置 GDN | 645.08 | 47.09 | 11.16 | 14.05 | 17.95 |
| ② 再加入共享专家 QMM | 643.67 | 48.02 | 12.29 | 14.76 | 17.95 |
| ③ 路由配对前 | 623.82 | 46.63 | 10.91 | 18.27 | 17.95 |
| ③ 路由专家配对 | 632.15 | 47.65 | 11.32 | 16.27 | 17.95 |
| ③ 再从 2K 起预留缓存 | 621.14 | 46.46 | 10.96 | 16.61 | 17.94 |

第二批按正反序测试，验证总时间从 9.995 秒降至 9.269 秒，四个请求的草稿均为 438 个，接受 287 个。只开 GDN 时 CPU 用时和进程能耗均值更低，再加共享专家 QMM 后吞吐更高。

第三批中，2K 起预留缓存的版本在 8K 输入上分别跑出 42.13 与 50.09 tok/s。两次都保留。发布路径将目标模型的分块写入推迟到已处理 16,384 个 token 后。下表包含最终追加复测，没有将实验版与发行策略的轮次混在一起。

| 最终短中提示对照 | Prefill tok/s | 平均首 token 秒 | Decode tok/s | CPU 秒 | 进程 J | MLX 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|
| 路由配对前，三轮 | 626.36 | 5.313 | 46.42 | 11.02 | 17.80 | 17.95 |
| 最终策略，两轮 | 639.02 | 5.208 | 45.98 | 11.49 | 17.45 | 17.95 |

### 权重复用能省下多少读取

从 512 token 提示采集每层实际路由。重复比例是窗口内重复出现的专家数占全部选择的比例。一个专家命中三次时，两两配对只能节省一次读取，所以要另列可配对比例。回放使用真实权重和采样路由、合成激活，包含 Gate/Up 与 Down 两次调度。

| 窗口 | 选择重复比例 | 可配对复用比例 | MoE 每层耗时中位数 |
|---|---:|---:|---:|
| 2 行 | 19.72% | 19.72% | 193.40 → 190.24 μs |
| 3 行 | 29.43% | 22.37% | 268.37 → 256.99 μs |
| 4 行 | 35.71% | 26.34% | 347.51 → 333.23 μs |

[验证内核](src/gabbro/cpp/verify.h) 让命中同一专家的两个位置分别负责不同的输出通道。一次解包得到的权重供两个位置共用，两个 FP32 分量独立累加。原始槽位、Down 投影和 top-8 合并次序保持不变。表中的可配对比例只描述 Gate/Up 的机会，未直接测量 DRAM 带宽。

### 长上下文怎样避免反复拼接

原路径每次追加都要拼接历史 K、V 和 QSA 索引。现在以 128 行为单位预留容量，通过 MLX 切片更新追加，只给注意力返回当前有效区间。若草稿被拒绝，下一次写入从接受的逻辑位置开始。已有快照仍然可以独立恢复。

独立测试向 20 个 FP16 K/V 张量每次追加三行，排除首次扩容。8K、16K、32K 的中位耗时分别从 1.27、2.43、4.46 ms 降至 0.60、0.99、0.87 ms。这只能说明追加操作变快。下面才是完整生成请求。

16,896 token 输入，固定 MTP 深度 3，各版本独立加载，先填充一次，再完整命中同一前缀两次，每次生成 256 token。基线首次填充读盘约 587 MiB，其他版本均不到 1 MiB。为减少文件缓存状态的影响，下表只对比两次前缀命中。

| 构建 | Decode tok/s | 验证秒 | CPU 秒 | 进程 J | MLX 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| 路由配对前 | 21.81 | 9.71 | 6.29 | 9.19 | 19.28 |
| 加入路由配对 | 22.69 | 9.39 | 5.96 | 7.03 | 19.28 |
| 再加入分块缓存 | 23.44 | 8.97 | 5.34 | 5.14 | 19.28 |
| 最终 16K 策略复测 | 23.87 | 8.75 | 5.16 | 6.40 | 19.28 |

最后两行在此长度走相同计算路径，两次构建仍有测量波动。16K 是依据现有样本选择的边界。还需要更多长度、语言与模型才能确认最佳切换位置。这里没有测量整机电量或独立 GPU 功耗。

<a id="study-9"></a>

## 如何复核一次生成

先用 [操作手册](src/gabbro/README.md) 准备相同的模型、分块和 ANE 模式。下面是一个便于检查返回字段的请求。要复测表格中的数字，还需固定相同的语料、输入 ID、预热顺序和计时范围。

```sh
curl -fsS http://127.0.0.1:18092/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-oQ3e-mtp",
    "prompt": "def binary_search(values, target):",
    "temperature": 0,
    "max_tokens": 128,
    "mtp_depth": 2,
    "adaptive_mtp": false,
    "cache_prompt": false,
    "return_token_ids": true,
    "stream": false
  }'
```

| 问题 | 查看哪些字段 | 如何判断 |
|---|---|---|
| 是否重用了输入 | `cached_tokens`、`ttft_s` | 先把冷填充与前缀命中分开。完全命中时没有新的 Prefill 工作量 |
| 生成慢在哪里 | `decode_tps`、`draft_wall_ms`、`verify_wall_ms` | 后两项含主机调度与等待。结合 `depth_counts` 判断本轮验证了几个候选 |
| 草稿有没有节省工作 | `drafted`、`accepted`、`lookup_drafted`、`lookup_accepted` | 草稿数非零时再计算接受率。原文查找已计入总数，不要重复相加 |
| CPU、内存和 SSD 有什么变化 | `cpu_ns`、`mlx_peak_bytes`、`footprint_end_bytes`、`disk_read_bytes`、`disk_write_bytes` | MLX 峰值与进程结束时占用含义不同。系统不提供磁盘计数时字段可缺失 |
| 节能是否可信 | `process_energy_nj` | 除以十亿得到进程归因焦耳数。和相同输出量、相同缓存条件的对照比较 |
| 答案从哪里改变 | `token_ids`、`depth_counts` | 非流式返回 ID。先找首个不同位置，再固定深度，检查状态和回滚边界 |

### 发布前检查了什么

- **GDN**　分别运行长提示预热和短序列冷启动，检查 2、3、4 行窗口的 FP16 输出与每一步 FP32 检查点。独立探针不匹配时验证逐步路径。
- **MoE 和缓存**　40 层 × 3 种窗口共 120 组输出对照。另测重复专家、跨页追加、局部拒绝、快照不可变性及回到单行解码。
- **服务**　合并前完成 20 项原生 API 检查。CLI 对照涵盖 62 个选项、11 个客户端适配器的隔离替身、五种吞吐语料、Qwen3 实际推理与 SSD 缓存重启。
- **发行包**　r4 解压后核验 899 个文件，再运行离线内核与版本检查。发布包校验没有重新启动 HTTP 服务。二进制、WebUI、模型与用户配置的安装位置见[原生手册](src/gabbro/README.md)。

从源码复核时，在仓库根目录执行以下命令。准备 SDK、专用 Metal 库和模型的步骤见[从源码构建](README.zh.md#从源码构建)。

```sh
./local/m1max/check-kernels
./local/m1max/check-kernels --cold
./local/m1max/check-kernels --model /path/to/Qwen4-35B-A3B-oQ3e-mtp
```

### 还没有解决的问题

当前已验证的优势集中在长提示复用。短中请求的变化仍受后台负载、路由重合率和草稿接受率影响。共享权重只覆盖特定投影，尚未让 Down 投影跨 token 共享。完整前缀命中后，验证仍占约 8.75 秒，超过同一请求的草稿时间 1.93 秒。对于草稿命中率低的文本，选择合适的验证深度仍有研究价值。

早期自适应 MTP 三方对照里，上游 Python、历史优化 Python 和 r3 原生版分别测得 58.16、69.18 和 42.67 tok/s。各版分块、计时边界与部分输出不同。现阶段没有足够证据声称原生服务在所有输入上都超过上游，也不能用某段代码续写峰值代表日常聊天速度。

## 源码导航

[请求与采样](src/gabbro/cpp/decode.h) · [模型与缓存](src/gabbro/cpp/model.h) · [权重与 PLE](src/gabbro/cpp/weights.h) · [GDN](src/gabbro/cpp/gdn.h) · [MoE 验证](src/gabbro/cpp/verify.h) · [QSA](src/gabbro/cpp/qsa.h) · [管理界面](src/gabbro/web/) · [测试与命令](src/gabbro/README.md)

上游通用版的其他语言文档保留在 [日本語](README.ja.md) · [한국어](README.ko.md) · [Français](README.fr.md) · [Italiano](README.it.md)。提交问题前请阅读 [安全政策](SECURITY.md) 和 [贡献指南](docs/CONTRIBUTING.md)。

原生实现参考了 [Rapid-MLX 的 Qwen4 推理设计](https://github.com/raullenchai/Rapid-MLX/tree/8436db3c8b20c6d539cf8516c5e9948df52086e3/rapid_mlx)，运行时不依赖该项目。许可和第三方声明见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [QTIP](https://arxiv.org/abs/2406.11235) - oQh builds on QTIP's trellis quantization for LLMs by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa
- [FITQ](https://github.com/Morrowmake/fitq) - oQh uses FITQ's trellis code types (spec by Morrowmake, CC BY 4.0), and its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal
- [@robrrrrt](https://github.com/robrrrrt) - The shared oQh v2 expert offloader adapts the layout checks, slot cache and memory estimate from [Flint expert offload in #6404](https://github.com/jundot/omlx/pull/6404).
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
