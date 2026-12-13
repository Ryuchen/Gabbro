# M1 Max 单 ANE 与 GPU 混合推理

适用于当前仓库和已有的本地 Python、权重视图、MLX 原生扩展以及 Metal 程序。工作区基于 5872dbca。此目录属于项目内的独立实验。所有命令从仓库根目录执行。服务使用 Apple 私有接口，系统更新可能导致兼容性变化。

## 单请求服务器

```sh
.dev/run qwen4 --ane fp16 --mtp prose --ane-trace
```

OpenAI 兼容 API 在 http://127.0.0.1:18082/v1 ，模型名 Qwen4-35B-A3B-oQ3e-mtp。仅监听本机。首次请求加载权重并编译。按 Ctrl+C 正常停止。去掉 --ane-trace 可关闭诊断。--mtp prose 将草稿深度固定为 1。--ane mixed 复现只量化 ANE Z 投影、GPU 保留原位宽的实验。--ane int8 同时将 GPU QKV 改为 Q8，详见 .dev/d12/README.md。原始 .dev/run qwen4 仍走原来的配置与 18080 端口。

实验设置、日志和使用记录在 .dev/m1max-ane。应通过上述命令启动，启动器在模型加载期间限制编译范围，并为 fp16 模式选择不同的权重编译器。直接加载保存的设置不能复现这两项。该启动器只适合一个模型、一个进程、一个请求。勿在多模型服务中使用全局拦截器或进程级计数器。

程序通过筛掉共享专家来保留 30 个 GDN 层，因此上游会输出 no eligible MLP layers found。以 Qwen4 hybrid 行中的 gdn_layers 和实际 ANE_MEASURE 数据为准。长输入观察 gdn.operations、ane0_eval_ns 和 gpu_qmm_ns。少于一个完整 2048-token 投影块的请求仍在 GPU 执行。模型预填的最后一个 token 单独处理，实际分块以调度记录为准。短尾没有强制补齐。该实验依赖当前编译好的私有运行时。系统驱动自身的缓存由 macOS 管理。

## 复测

同机串行执行，保留独立标签，以免覆盖早先的 JSONL。实际线上接口自测会临时占用 18082，结束后关闭。全模型测试会分别加载模型。基础依赖仍使用已有 .dev/run 和 .venv。不要以 Python -O 运行。

```sh
.dev/run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_qwen35_gdn_prework.py tests/test_qwen35_ane_prefill.py tests/test_qwen35_q4_mlp.py
.dev/run python -u .dev/d11/layer.py layers2
.dev/run python -u .dev/d11/layer.py layerfp2 fp16
.dev/run python -u .dev/d11/draft.py draft2
.dev/run python -u .dev/d11/bench.py pilot2
.dev/run python -u .dev/d11/bench.py fp2 --kind fp16 --modes gpu gdn --length 2049 8193 --reps 2
.dev/run python -u .dev/d11/bench.py int2 --kind mixed --modes gpu gdn fused --length 2049 --reps 3
.dev/run python -u .dev/d11/bench.py final2 --kind fp16 --modes gpu fused --length 2049 8193 --reps 3
.dev/run python -u .dev/d11/smoke.py
.dev/run python -u .dev/d9/run.py hybrid12 --ane fp16 --profiles code_python --length 2049 --tokens 128 --variants all --reps 2
```

如需重建 C++ 图扩展，运行 .dev/run sh .dev/d8/build.sh。独立脚本 d9 可把 ANE 预填与 C++ 图复用和三项融合组合起来。HTTP 服务器沿用 oMLX 自己的 Decode。d11/summary.py 按归档标签复核本次结果。微基准输入来自随机数，权重来自实际模型。全模型输入为固定种子 Python 代码续写。用 trial 大于零的记录计算稳态结果。

## 归档说明

- .dev/results/d11/base.patch 保存本轮前工作区的既有改动。hybrid.patch 是本轮对跟踪文件的增量。已验证在 5872dbca 的对应源码上依次应用两份补丁可得到工作区这三个文件。现有工作区无需再次应用。
- .dev/d11 为试验、复核和进程内配置代码。.dev/serve_qwen4.py 是项目内启动器。.dev/d8 和 .dev/d9 为可选的原生 Decode 实验。
- pilot 为初筛。fp 为未重用 Metal 融合的 FP16 试验。int 为 INT8 融合原型。final 直接使用本轮仓库改动。gpu 是同一进程内绕过 ANE 计算的基线，双方保留相同的已编译程序。gdn 复现原先的非融合后处理。fused 使用已有的融合预处理和输出门控。仅在满足原有条件时走融合，其余层保留原路径。
- 归档没有虚拟环境、权重、服务配置、凭据和二进制文件。原始测试的代码续写文本只包含基准语料生成结果。
