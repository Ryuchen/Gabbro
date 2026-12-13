# oMLX 本机开发与单请求测试

在仓库根目录执行下列命令。每条开发或测试命令都用 `.dev/run` 包装，无需激活 venv。直接执行 `omlx` 或只激活 venv 会沿用原来的用户环境。

```sh
.dev/run python -V
.dev/run omlx serve
```

开发服务绑定 127.0.0.1 的 18080 端口，用 Ctrl+C 退出。配置、日志、模型和服务缓存位于 `.dev/runtime/`。本地 Python 在 `.dev/python/`，依赖在 `.venv/`，临时文件与工具缓存主要在 `.dev/tmp/`、`.dev/cache/` 和 `.dev/home/`。编译产物也会出现在仓库的 build、omlx.egg-info 和 omlx/custom_kernels 中。所有这些目录和本机脚本均被 Git 忽略。注意 `git clean -fdx` 会删除本地模型。

包装器只为子进程设置环境，清除继承的密钥、代理和用户配置。它仍使用 macOS、Xcode 和 Metal，无法阻止任意程序访问绝对路径。不要用它执行需要个人凭据的 Git 操作。解释器和可执行入口含绝对路径，移动仓库后需重建环境。

## M1 Max 单请求服务

```sh
.dev/run qwen4
```

这条命令在本机回环地址 127.0.0.1 的 18080 端口启动独立服务，Ctrl+C 退出。只在命令启动时使用 `.dev/m1max/` 下的专用配置。其他开发服务和原 8000 服务不受影响。每次启动会校验固定版本的模型配套文件，允许执行通过校验的自定义 tokenizer，离线加载。只在信任该版本时使用。默认并发 1、预填充优先、FP16 激活、MTP 自适应深度上限 3、PLE SSD 映射。为复现单次冷输入基准，仅此配置关闭分页前缀缓存。连续复用长对话前缀时应单独比较缓存开启的收益。内存紧张时速度优先模式可能拒绝长请求。

| 启动命令 | 用途 |
|---|---|
| `.dev/run qwen4` | 混合任务，自适应 |
| `.dev/run qwen4 --mtp code` | 固定深度 3，适合复测代码样本 |
| `.dev/run qwen4 --mtp prose` | 固定深度 1，适合复测英文小说样本 |
| `.dev/run qwen4 --router split` | 在专用服务进程内单独执行 MoE Top-K，保留 MTP 自适应上限 3 |
| `.dev/run qwen4 --router split --mtp auto2` | 独立路由，MTP 自适应上限 2 |
| `.dev/run qwen4 --router split --mtp 2` | 独立路由，固定深度 2，仅用于对照 |
| `.dev/run qwen4 --resident` | 额外占用约 12 GiB，尝试让 PLE 常驻内存 |
| `.dev/run qwen4 --prepare` | 只生成专用配置，不启动服务 |

参数可组合。切换前请先退出上一个测试服务。固定深度和 PLE 模式在部分输入上会改变输出，不保证不同模式逐 token 一致。性能结果在 `.dev/results/tune/`。该目录只记录带 --tag 的实验。没有 --tag 的命令按原样记录到 `.dev/results/`。

```sh
.dev/run python .dev/prefill.py --trust-remote-code --lengths 4096 8192 12288 --inspect
.dev/run python .dev/prefill.py --trust-remote-code --lengths 2048 8192 --step 4096 --resident
.dev/run python .dev/prefill.py --trust-remote-code --lengths 1025 512 --profiles code_python novel_en --depths 0 1 2 3 4 6 --repeats 2
.dev/run python .dev/kernels.py qsa
.dev/run python .dev/moe_real.py
```

--depths 的 0 表示自适应。程序在未提交下一条请求时调整当前进程内的 MTP 深度，重置自适应种子并核对实际配置。内核测试单独执行，避免与其他 GPU 工作重叠。修改 Metal 头文件后需重新编译，命令如下。

## 开发验证

```sh
.dev/run env PIP_NO_INDEX=1 make kernels PYTHON="$PWD/.venv/bin/python"
.dev/run env HF_HUB_OFFLINE=1 python -m pytest -q tests/test_torch_stub.py
.dev/run env HF_HUB_OFFLINE=1 python -m pytest -q tests/test_scheduler.py tests/test_mlx_vlm_qwen4_exp_compat.py tests/test_qwen4_qsa_prefill_memory.py tests/test_qwen4_qsa_decode_gather.py -k 'qwen4 or custom_prefill_step or TestSchedulerConfig'
.dev/run python .dev/prefill.py --smoke --step 32
.dev/run python .dev/prefill.py --smoke --step 64
```

保留了本地依赖清单 `.dev/packages.txt`。xgrammar 使用项目的 torch stub，pip check 因而会报告缺少 torch。两层随机权重 Qwen4 只验证执行路径，不能用其性能数据推断 35B 模型的速度。96 个输入 token 中最后一个用于启动生成。

## Qwen4 单请求测试

默认目录为 `.dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp/`。权重和已有文件通过符号链接读取 `/Volumes/T1000/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp/`，外部源目录保持原样。源目录缺少 encoding_qwen4.py、qwen4_detector.py、generation_config.json 和 model.safetensors.index.json，这四个文件已按下列固定版本补在项目内。需要重建链接时用 `.dev/run python .dev/prepare_oq3e.py`。此脚本只允许从 Hugging Face 取回这四个小文件。开发服务的默认模型目录保持原样。

外部模型清单来自 mlx-community/Qwen4-35B-A3B-oQ3e-mtp 的版本 95e250a45e26d247056b33964ccea908bc3ac1cf，保存在 .dev/config/oq3e-manifest.json。--check 检查运行文件、配置与代码哈希、权重大小和分片头信息。--verify 还逐个读取权重计算 SHA-256。两者都不执行模型代码。

```sh
.dev/run python .dev/prefill.py --check
.dev/run python .dev/prefill.py --verify
```

先审查模型自带的 Python 文件。以下命令允许执行自定义 tokenizer 代码，仅在信任该版本时使用。测试直接调用仓库引擎，无需启动开发服务。避免其他推理任务同时占用统一内存和 GPU。

```sh
.dev/run python .dev/prefill.py --trust-remote-code
.dev/run python .dev/prefill.py --trust-remote-code --sweep 4096 1024 8192 512 2048
.dev/run python .dev/prefill.py --trust-remote-code --sweep 8192 4096 --lengths 16384
```

第一条使用调度器默认下限。--step 单独指定分块。--sweep 在同一个引擎中逐轮轮换测试顺序。两者只在本次引擎初始化期间覆盖下限，并核对实际分块。默认开启 MTP 和 FP16 activation，PLE 使用 SSD mmap。测试 PLE 常驻内存可加 --resident，需单独比较。输入为固定的 4096 和 8192 token，各预热一次再测三轮，每次生成 64 token，拒绝缓存命中的结果。只有输入长度超过较小的分块，才能区分不同大小。建议用 --lengths 8192 16384 复测较大的候选值。

在 `.dev/results/` 查看 JSONL 原始记录，排除 warmup，按同一输入长度比较首 token 延迟、prefill 速度、生成速度中位数及峰值内存。优先看实际分块 actual_chunks，避免把相同分块误认为不同实验。


## 汇总

用 `.dev/run python .dev/report.py .dev/results/qwen4-*.jsonl` 输出汇总。多次实验请明确列出对应的默认、轮换和长输入三个文件，避免混入其他运行。表中的 4096 和 8192 是同一进程轮换的结果，默认行则来自另一次模型加载。所有测试均直接调用 VLMBatchedEngine，使用 prefill_speed_priority=True 和 decode_fairness=False。历史报告 m1-max-oq3e.md 的默认行对应未修改的调度器。当前分支不传 --step 即运行新策略。首 token 延迟不含模型载入、分词和 HTTP 传输。输入使用 oMLX 内置 Python 代码语料，MTP 生成速度会受输出内容影响。

## 解码与质量对照

服务参数 `--router split` 在该进程中将 Qwen MoE 的 Top-K 从专家 Gate/Up 提取出来，使用原有独立内核。它只影响这个本地服务进程，重启时省略该参数即可恢复原路由。固定深度可能改变输出，日文样本曾出现明显重复。详细结果和限制见 `.dev/results/decode/summary.md`。

下列三条命令依次复现路由对照、自适应对照和读取结果。每条实验使用未用过的记录名，退出开发服务后串行执行。

```sh
.dev/run python .dev/compare_decode.py rerun-split
.dev/run python .dev/compare_decode.py rerun-combined --profiles novel_en code_python --reps 3 --variants stock-auto split-auto split-auto2 --quality stock-auto split-auto split-auto2 --checks 3
.dev/run python .dev/decode_report.py rerun-split rerun-combined
```

可选的 `.dev/run python .dev/decode.py rerun-diag` 记录深度和接受轨迹。用 `.dev/run python .dev/decode.py rerun-warm --profiles code_python novel_en novel_ja --variants auto roll --reps 2 --extra` 复查第一层算子以及未采纳的预热策略。额外诊断开销使该组时间只适合组内比较。实验会在项目内的 JSONL 里记录内置题目对应的模型输出。

## GPU 剖析

项目内的 `.dev/results/gpu/report.html` 可离线查看。明细汇总见 `metrics.json`。正常与拆分提交的时间戳按不同用途解读。这里的 GPU 覆盖率是本进程已提交命令在 GPU 上起止区间的并集占比，无法量到 ALU 占用率或 DRAM 硬件流量。

采集器只在独立测试 Python 进程中临时记录 Metal 管线名称和缓冲区的提交、开始、结束时间。进程退出后失效。正常服务没有加载它。默认参数为 1,025 tokens，生成 128 tokens，MTP 自适应 3，原路由，FP16，PLE mmap。原始记录如下复现，名称需未使用。运行期间避免同时加载其他模型。

```sh
.dev/run sh .dev/gpu/build.sh
.dev/run python .dev/gpu/run.py normal-new
.dev/run python .dev/gpu/run.py long-new --length 8192 --profiles code_python --reps 2
.dev/run env MLX_MAX_OPS_PER_BUFFER=0 python .dev/gpu/run.py isolate-new --detail --profiles novel_en --modes 1 2 3 --tokens 20 --reps 1
.dev/run env MLX_MAX_OPS_PER_BUFFER=0 python .dev/gpu/run.py longdetail-new --detail --length 8192 --profiles code_python --reps 1 --tokens 20 --modes 1
.dev/run python .dev/gpu/analyze.py normal-new long-new isolate-new longdetail-new
```

每个 JSONL 的 trial 0 为预热，正式测量按 serial 与同名 TSV 对应。TSV 列依次为编号、主机提交前时刻、GPU 开始与结束时刻（均为秒）、管线名称列表。拆分组专用于定位内核，结果含重叠和额外开销。合成带宽基准脚本为 `.dev/gpu/bandwidth.py`，复跑须先在项目内备份已有的 bandwidth.tsv。该脚本中去掉掩码及简化点积的两个对照均不保证数值正确，严禁作为推理结果。运行 `.dev/run python .dev/gpu/report.py` 可用原来的 normal、long、isolate、longdetail 和 bandwidth 记录重新生成本次报告。

## 性能与资源对照

从 D24 起，后续本机性能对照同时记录 TTFT、预填与生成速度、CPU 秒、进程物理内存与 RSS 峰值、MLX 峰值、进程磁盘读写、Metal 时间和常驻缓存大小。首次触及和重复访问分开报告。共用采集代码为 .dev/bench_resources.py，完整调用见 .dev/d24/bench24.py，单位及局限见 .dev/d24/README.md。未采集的指标标为未测，不按零处理。
