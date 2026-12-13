# oMLX Native · 在 M1 Max 上运行本地大模型

[下载 v0.8.7r4](https://github.com/Ryuchen/omlx/releases/tag/v0.8.7r4) · [累计改动与实测](README.zh.md) · [原生服务手册](local/m1max/README.md) · [接口覆盖表](local/m1max/routes.csv) · [上游 oMLX](https://github.com/jundot/omlx)

这是 [Ryuchen/omlx](https://github.com/Ryuchen/omlx) 的原生推理分支。它把 Qwen4 的模型加载、分词、预填充、逐 token 生成、缓存和 HTTP 服务放在同一个 C++20 进程中，用 MLX 和 Metal 执行模型计算。你可以直接在浏览器里聊天，也可以把现有客户端指向本机的 OpenAI 兼容接口。

项目围绕一台 **Mac Studio · M1 Max · 64 GiB 统一内存** 开发，优先解决单个请求的两个问题。输入很长时，用户要等多久才能看到第一个 token？开始回答后，每秒能稳定生成多少 token？为此，基准同时记录 CPU 时间、内存、磁盘读写和进程能耗，并逐个比较生成的 token ID。

> **版本说明**　发布包 `v0.8.7r4` 包含 [PR #3](https://github.com/Ryuchen/omlx/pull/3) 的验证内核、缓存和性能统计更新。执行 `./local/m1max/omlx --version` 可检查版本，包内的 `REVISION` 记录了对应的源码提交。

## 选一个入口

| 目标 | 入口 | 适用范围 |
|---|---|---|
| 在本机运行原生服务 | [独立包](https://github.com/Ryuchen/omlx/releases/tag/v0.8.7r4) | Apple Silicon，预编译包要求 macOS 27.2 或更新版本。运行时无需 Python |
| 研究单请求推理、修改 Metal 内核 | [原生源码](local/m1max/) 和 [构建说明](README.zh.md#从源码构建) | 重点验证 Qwen4-35B-A3B-oQ3e-mtp。专用优化按设备和权重布局启用 |
| 使用更多模型架构、连续批处理或通用服务器 | [保留的 Python 实现](omlx/) 和 [上游中文指南](https://github.com/Ryuchen/omlx/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/README.zh.md) | 使用独立的 Python 环境。它与原生服务有不同的命令入口、模型覆盖和调度方式 |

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
- **接口**　提供 Chat Completions、Completions、Responses、Messages、分词、流式输出、工具调用和部分结构化输出。视觉、语音、向量与重排各有模型和语义限制，详见[接口范围](local/m1max/README.md#接口范围)。
- **管理**　复用上游 WebUI 模板与资源，支持模型管理、缓存、用量、日志、基准测试和原生参数。CLI 覆盖服务、诊断、启动器和部分集群检查。多机推理和连续批处理尚未完整迁移。
- **硬件**　GPU 承担目标模型推理和验证。ANE 只参与特定草稿投影，依赖 Apple 私有接口。CPU 负责调度、分词和取数等工作。没有把整个模型统一转换为 INT8。

## 源码导航

[请求与采样](local/m1max/cpp/decode.h) · [模型与缓存](local/m1max/cpp/model.h) · [权重与 PLE](local/m1max/cpp/weights.h) · [GDN](local/m1max/cpp/gdn.h) · [MoE 验证](local/m1max/cpp/verify.h) · [QSA](local/m1max/cpp/qsa.h) · [管理界面](local/m1max/web/) · [测试与命令](local/m1max/README.md)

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
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
