# oMLX · 在 Apple Silicon 上运行本地模型

[上游 jundot/omlx](https://github.com/jundot/omlx) · [中文完整指南](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Français](README.fr.md) · [Italiano](README.it.md)

oMLX 将 Mac 上的模型目录变成可供多个客户端使用的本机推理服务。文本生成、视觉语言、Embedding 和重排模型按目录发现。这个 Fork 便于在同一台 Mac 上比对模型加载、长提示处理和缓存行为。

## v0.8.7r2 · M1 Max 原生服务

[下载独立包](https://github.com/Ryuchen/omlx/releases/tag/v0.8.7r2) · [原生版使用指南](local/m1max/README.md) · [功能差异](local/m1max/routes.csv)

此版本来自 Ryuchen/omlx。解压后进入 Qwen4-Native，运行 `./local/m1max/omlx serve --port 18092`，访问 [本机控制台](http://127.0.0.1:18092/admin)。预编译包需要 Apple Silicon 和 macOS 27.2 或更新版本。运行时使用 C++、MLX 和 Apple 系统框架，无需 Python。包内含 Whisper Tiny，语言模型需另行提供。M1 Max 上验证过 Qwen4-35B-A3B-oQ3e-mtp 与 Qwen3-0.6B-4bit。原生服务仍有功能限制。

## 通用 Python 版

使用 Apple Silicon、macOS 15+。只想使用应用时，可下载[上游 macOS 安装包](https://github.com/jundot/omlx/releases)。已有服务时先确认端口和模型目录，避免启动第二个实例。

在命令行已安装 `omlx` 的环境中，将各模型放在独立子目录，指定共同的父目录。

```sh
omlx serve --model-dir ~/models
```

打开 [本机聊天页面](http://localhost:8000/admin/chat)，选择实际加载的模型。OpenAI 兼容客户端使用 `http://localhost:8000/v1`，模型名与服务公布的 ID 一致。若启用鉴权，在客户端单独配置密钥。

| 症状 | 先查什么 |
| --- | --- |
| 客户端没有列出模型 | 父目录、模型格式和服务端加载日志 |
| 长提示首次响应慢 | 把首次预填充和后续生成分开计时，复测相同前缀 |
| 内存压力持续增加 | 对照上下文长度、并发数和活跃模型，再评估缓存设置 |

## 修改一个组件

从 [Makefile](Makefile) 选择构建目标。开发环境使用 Python 3.11–3.13。`make dev` 安装开发依赖并构建自定义内核，`make dev-no-kernels` 适合无需内核的变更。修改 [Web 管理界面](apps/omlx-web/) 后运行 `make web`。原生应用见 [SwiftUI 客户端](apps/omlx-mac/)。

复现实验请附芯片、统一内存、模型量化、提交号和冷暖缓存条件。日志中移除用户提示词与凭据。提交前阅读 [安全政策](SECURITY.md) 和 [NOTICE](NOTICE)。

完整英文说明与历史参数见[迁移前文档](https://github.com/Ryuchen/omlx/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/README.md)。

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
