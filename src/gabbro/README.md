# Gabbro 0.8.7r4 · M1 Max 本地 C++ 推理服务

[项目首页](../../README.md) · [累计改动与实测](../../README.zh.md) · [接口覆盖表](routes.csv)

当前服务面向本机 Mac Studio 的 Apple M1 Max、10 核 CPU、24 核 GPU 和 64 GiB 统一内存。已实测 Qwen4-35B-A3B-oQ3e-mtp 和 Qwen3-0.6B-4bit。每次处理一个请求，单进程只保留一个活跃模型。启动、分词、视觉编码、预填充、解码和接口处理都不调用 Python。

## 命令行接口

```sh
./gabbro --help
./gabbro serve --help
./gabbro launch list
```

- `serve` 默认监听本机 8000 端口。项目入口默认使用 `.dev/cpp/home/.gabbro`，可用 `--base-path` 或 `GABBRO_BASE_PATH` 覆盖。未配置模型目录时，项目入口会读取 `.dev/cpp/default-model` 和 `.dev/cpp/models`。用 `--model-dir` 指定包含模型子目录的父目录，多个目录用逗号分隔。启动按需加载模型。
- 参数优先于环境变量，环境变量优先于 settings.json。显式的非敏感 CLI 设置会写入该文件。API 密钥和 headless 开关仅在当前进程生效。非回环地址需要启用密钥验证。启用 TLS 后，HTTP 仅绑定 127.0.0.1，HTTPS 使用配置的地址。建议将测试和常用配置分到不同的 `--base-path`。
- `launch list` 只检查工具。执行 `launch TOOL` 会启动对应客户端，某些客户端会在其配置目录中写入服务地址、模型和访问密钥。不要把未信任的文件传给 `--mcp-config`，配置中的 stdio 命令会按需运行。
- 原生引擎仍然串行执行生成任务，`--max-concurrent-requests` 控制等待队列。内存保护使用各档预留量和自定义上限。SSD 保存整个前缀检查点，缓存目录下的 native-v1 与上游分页缓存分开。集群诊断使用原生 MLX，Python 相关运行时字段为空。集群规划提供内存估算，无法据此确认某种模型可跨机器运行。
- 外部工具的首次安装、登录、权限和交互仍由客户端负责。原生 OpenClaw 集成设置工具配置档，保留用户已有的执行审批策略。MCP 支持 stdio 和 HTTP 请求响应，未覆盖旧版独立 SSE 传输。原生 CLI 并不扩展模型架构支持范围。

重新构建可运行 `src/gabbro/build`。除原有 SDK 外，构建需要 OpenSSL 3 和 yaml-cpp 0.8，可以通过 `OPENSSL_ROOT`、`YAML_CPP_ROOT` 指向本地前缀。构建脚本只在项目内放置所需文件。运行 `node src/gabbro/check-cli.cjs` 验证命令、临时服务和客户端替身。测试使用独立 HOME，存在 `.dev/cpp/models/Qwen3-0.6B-4bit` 时还会验证推理、批量嵌入和跨进程缓存。

## 原生专用入口与检查

在仓库根目录运行以下命令。默认模型目录为 .dev/cpp/models/Qwen4-35B-A3B-oQ3e-mtp。可以传入 --model 指定外部目录，也可以将绝对路径写入 .dev/cpp/default-model 的第一行。启动时只读已有权重，不会执行模型附带的代码。独立包不含语言模型权重。如果默认目录不存在，使用 src/gabbro/serve --lazy 打开控制台，然后下载或注册兼容模型。

~~~sh
src/gabbro/serve --version
src/gabbro/serve --lazy
~~~

本地控制台位于 http://127.0.0.1:18092/admin ，支持查看资源、管理模型、清空前缀和 PLE 热点缓存、测试文字或图片。客户端 API 地址为 http://127.0.0.1:18092/v1 。加载默认 Qwen4 后，在无密钥、启用用量历史时可在另一终端执行以下检查。

~~~sh
src/gabbro/check-native
curl -sS http://127.0.0.1:18092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-oQ3e-mtp","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":64,"temperature":0}'
~~~

按 Ctrl-C 结束前台进程。服务只绑定 IPv4 回环地址，不配置系统常驻任务。默认无密钥，只适用于可信单用户本机，不要把端口代理到共享网络。可通过 --key-file FILE 读取 16 至 1024 字符的密钥首行，API 使用 Bearer 或 x-api-key。登录后控制台和聊天页共用 HttpOnly、SameSite=Strict 会话。服务重启后需要重新登录。

## WebUI

gabbro serve 默认入口为 http://127.0.0.1:8000/admin 。控制台和聊天页使用本仓库 web 的模板、字体、图标、样式和脚本，支持 12 种语言。点击控制台底部引擎版本区的 Gabbro 版本号，或在登录后打开 /admin/dashboard#native，可调整分块、MTP、当前进程的 ANE 模式及清空缓存。

界面保留上游的布局和菜单。功能受下文原生接口范围限制，部分上游操作会提示不支持或不可用。性能测试只支持单请求。原生版本不向上游上传成绩。语言和主题偏好、用量历史开关、常用采样设置可通过面板调整。部分服务器、缓存和网络设置只能按原生引擎支持的方式配置。

从完整仓库执行 src/gabbro/build 会先运行 src/gabbro/build-web。首次生成页面需要 Node.js 和 npm，锁定的构建依赖和缓存均保存在 .dev/cpp/web-tools 下。运行服务以及从独立包重新编译 C++ 均无需 Node.js 或 Python。

## 模型与参数

| 参数 | 行为 |
|---|---|
| --model DIR | 指向受支持的 MLX 权重目录，目录名作为默认模型 ID |
| --register ID=DIR | 可重复指定。按请求中的 model 切换，先卸载再加载，显式路径由启动者提供 |
| --port N | 默认 18092 |
| --chunk N | 预填充分块 32 到 8192，默认 1024。速度优先时至少 2048。分块可能影响浮点舍入和生成序列。 |
| --depth N | MTP 深度上限 0 到 3，默认 3。设为 0 使用单步解码 |
| --ane prompt | 默认。MTP 提示词投影使用 ANE。on 还包括逐步草稿解码，off 完全关闭 |
| --lazy | 首次使用时才加载主模型，适合前端转发进程 |
| --speech-model FILE | 默认使用包内 .dev/cpp/models/ggml-tiny.bin |
| --peer MODEL=PORT | 将指定模型的推理请求转发到另一台本机回环服务，需要其注册相同模型 ID |
| --mcp NAME=PORT | 注册本机回环地址下的 /mcp HTTP 服务 |
| --searxng PORT | 使用本机 SearXNG 的 /search JSON 接口 |
| --fetch-host DOMAIN | 允许 /v1/web/fetch 访问该 HTTPS 主机，不跟随跳转。只配置可信公开域名 |
| --native-loop | 兼容旧启动命令，始终进入 C++ |

Qwen4 路径要求 7 个原始 safetensors 分片、40 层、128 个 PLE 分区、3-bit 路由专家、4-bit MTP 路由专家和 6-bit 输出投影。稠密路径支持部分 Qwen2 和 Qwen3 的普通或 affine 分组量化 MLX 权重，不支持 RoPE 缩放和滑窗模型。Qwen2 尚无实机验证。Qwen3 实测使用 mlx-community/Qwen3-0.6B-4bit，版本 73e3e38d981303bc594367cd910ea6eb48349da8。稠密模型走 GPU，不使用 Qwen4 的 ANE 草稿投影。切换模型需要重新加载权重。

## 接口范围

下表按上游推理协议列出本机路由。不同接口的可选参数和协议事件只覆盖下面的本机需求。

| 入口 | 本机实现 |
|---|---|
| GET /health、/api/status | 进程、活跃模型、内存、前缀和生成计数 |
| GET /v1/models、/v1/models/status、/v1/models/{id} | 注册列表、加载状态和单模型信息 |
| POST /v1/models/{id}/load、/v1/models/{id}/unload | 加载和释放模型 |
| POST /v1/chat/completions、/v1/completions | 文本、ID 输入、流式输出、工具选择与结果回传 |
| POST /v1/messages、/v1/messages/count_tokens | Messages 消息、流式事件和 token 统计 |
| POST /v1/responses | 单轮生成、流式事件和 previous_response_id 续接 |
| GET、DELETE /v1/responses/{id} | 查询和删除当前进程中保存的响应 |
| POST /tokenize、/v1/tokenize、/detokenize、/v1/detokenize | 文本与聊天分词、ID 解码 |
| POST /v1/embeddings | 末位置的归一化隐藏向量，Qwen4 为 2048 维，实测 Qwen3 为 1024 维，未针对向量检索训练 |
| POST /v1/rerank | 根据 Qwen4 对 yes 和 no 的条件概率排序 |
| POST /v1/decisions、/v1/systemone | 文字谓词、选择和评分读出，使用单 token 标签 |
| DELETE /api/cache | 清空当前模型的前缀和热点行缓存，不删除已保存的 Responses |

支持 temperature、top_p、top_k、min_p、seed、logit_bias、presence_penalty、frequency_penalty、repetition_penalty、max_tokens、stop。非零温度或分数调整走单步采样。聊天默认关闭思考。chat_template_kwargs.enable_thinking 可开启。工具支持 auto、none、required 和指定函数，强制工具模式需关闭思考。工具调用由客户端执行。声明工具时，服务先收集结果再发送结构化调用。

图片通过 chat 的 image_url 或 Responses 的 input_image 传入 base64 data URL，Messages 支持 base64 image。每条请求最多 4 张，HTTP 请求体上限 12 MiB。图像使用 ImageIO 解码为 sRGB，并经过 27 层视觉编码、空间合并及多维旋转位置编码。不读取任意本机文件，也不自动下载远程 URL。聊天还接受 video_url 的 MP4 或 MOV data URL。最多十分钟，每段均匀采样至多八对帧，按两帧卷积及时间戳编码，每个请求合计最多八个视觉片段。视频不提取音轨。聊天 input_audio 接受 base64 音频，使用 Whisper 转成文本后交给语言模型。

Qwen4 贪心生成沿用默认 MTP 调度。在单次请求中设置 `"mtp_strategy":"cost"`、`"adaptive_mtp":true` 和大于零的 `mtp_depth`，可启用按剩余生成时间选择验证深度的实验路径。启用 ANE 且硬件支持固件事件时，这条路径还会将至少 32 行的 MTP 共享专家 Gate/Up 投影交给 ANE。该模式与默认模式共享模型权重，额外的 ANE 程序在首次使用时加载。

Qwen4 文本请求的输入与输出合计最多 65,536 token，稠密模型最多 16,384。实际限制取决于检查点和保存的上下文设置。单次输出最多 8192。cache_prompt=false 绕过前缀缓存。前缀按 token 压缩树找到同一生成模式下最长的已保存快照，包含 GDN、PLE、KV 和草稿状态。每个引擎最多保留八个快照，按张量逻辑大小估算不超过 2 GiB 或 MLX 内存上限的 1/16，取较小值。图片不参与前缀复用。Responses 默认存于进程内，最多 32 条且合计不超过 32 MiB，store=false 关闭当次保存。退出进程后清除。

## 原生接口扩展

- 非流式 Chat 可请求 logprobs=true、top_logprobs=0 至 20。概率取目标模型经惩罚和偏置调整后的 logits，位于温度和截断采样之前。工具和 stop 不支持同时启用此项。
- response_format 支持 text、json_object 和 json_schema 的常见对象子集。字段须全部列入 required，支持嵌套对象、数组、字符串、数字、布尔、null、枚举与常量。使用 PCRE2 约束贪心单步解码。不要同时启用工具、思考、非零温度或 stop。达到长度上限时可能只有部分 JSON。
- GET /v1/audio/voices 列出本机声音。POST /v1/audio/speech 使用 macOS 已安装语音，默认中文，输出 WAV 或原采样率 PCM。没有调用扬声器。POST /v1/audio/transcriptions 接收 multipart 的 file、language、prompt、response_format 和 stream，支持 text、json、verbose_json 和分段 SSE。最长十分钟。POST /v1/audio/process 使用 model=native-filter 对上传音频做高通和峰值调整，输出 16 kHz 单声道 WAV。
- WebSocket /v1/audio/transcriptions/realtime 接收 start、16 kHz 单声道 PCM16 二进制帧和 stop。每八秒或结束时提交一段。/v1/realtime 接收 24 kHz 单声道 PCM16，支持 session.update、input_audio_buffer.append、clear、commit 和 response.create。语音回答由 Whisper、Qwen4 和系统语音合成串联完成，先输出文字，再输出语音。此连接占用单请求进程，支持 response.cancel 在 token 或音频分片边界取消当前回复。系统同步合成时须等待返回。暂不支持自动断句、声控抢话和实时工具调用。
- GET /v1/mcp/servers、/v1/mcp/tools 和 POST /v1/mcp/execute 支持本机 MCP HTTP 的初始化、工具列表和调用，名称使用 server__tool。/v1/web/search 支持 DuckDuckGo、带密钥的 Brave 以及本机 SearXNG。未配置搜索服务时，显式搜索请求默认使用 DuckDuckGo。/v1/web/fetch 只处理明确允许的 HTTPS 主机，返回简单去标签文本。服务不执行模型生成的命令。向已配置的提供方发送请求可能使数据离开本机。
- GET /admin/api/usage 按小时、日期和模型聚合。POST /admin/api/stats/clear 清除当前进程的近期记录和生成计数，保留 SQLite 历史。/admin/api/cluster/runtime 仅显示本机转发配置。
- 仅有手动配置的本机模型路由。转发支持流式响应，工作进程须自行配置模型。不能将启用密钥的工作进程作为无密钥的转发目标，客户端密钥不转发。暂不跨进程查询历史响应。

## 本机管理及测试

控制台提供模型选择、LoRA、参数、配置保存、下载、单请求压测和用量查询。模型列表随刷新扫描 .dev/cpp/models。下载由管理员手动触发，只收取允许的顶层文件。HF 固定到提交，按元数据验证大小及可用的 SHA-256。ModelScope 下载与重试尚未实测。检查更新可能请求网络。请只加载可信权重。

- 配置与集成。可修改 model_dirs、idle_timeout_seconds、prefill_priority、模型采样参数及部分客户端映射。目录变更会重新扫描，只有托管目录中已卸载、未固定的非默认模型可从面板删除。配方导入和联网获取的最佳设置只应用原生引擎支持的字段。服务重启复用当前程序和启动参数，登录会话失效。
- 桌面集成。项目版默认无权写入桌面客户端目录。显式提供 --desktop-home DIR 后，可从管理页配置或恢复 Claude Desktop。写入操作由管理员触发。会备份已有设置，需手动重启客户端。API 密钥和提供方令牌可能保存在本机配置文件中。
- 模型目录。支持 Hugging Face 和 ModelScope 的搜索及列表。M1 Max 推荐页按六个 MLX 社区 Qwen3 4-bit 版本的真实权重分片大小、KV 需求、Metal 内存上限和磁盘空间筛选。估算速度采用 400 GB/s 标称带宽和 75% 利用率，仅供排序。通用搜索不推测 U32 量化张量的文件大小。
- 上传。HF 仓库创建、LFS basic 上传、提交、任务查询与取消通过本机模拟服务测试。没有真实发布测试，不支持分片 multipart 传输。取消无法撤销服务端已经接收的数据。请核对目标仓库及可见性。
- 评测。单请求准确率队列使用仓库内 13 个非代码数据集，支持进度、取消和逐题结果。HumanEval、MBPP、LiveCodeBench 需要独立的代码执行沙箱，当前未启用。上下文验证会实际预填充并生成一个 token，成功后写入模型设置，受模型上限和可用内存约束。
- ANE。加载 Qwen4 并启用 MTP 后，从 #native 比较关闭、仅预填充和全程使用 ANE 投影。默认输入 1,024 token，最多生成 32 token。每种模式预热一次，正反序各测一次。按总耗时从输出与 GPU 一致的选项中推荐，需手动保存。峰值为 MLX 分配器统计，能量为进程归因值，整机功耗需另测。
- 回归检查。用 Node.js 运行 `node src/gabbro/check-admin.cjs /path/to/Qwen3-0.6B-4bit`，测试在 .dev/cpp/tmp 下创建临时服务、独立密钥和桌面目录，结束时清理。每个数据集只抽一题检查执行链路，结果不用于衡量模型质量。
- 菜单栏登录。/admin/auto-login 只接受主密钥，成功后跳转到控制台或聊天页，临时会话有效期一天。兼容入口会从查询参数读取密钥，可能在浏览器历史中留下记录。日常登录建议使用表单。
- 安全与状态。可用 --key-file，也可通过 POST /admin/api/setup-api-key 提交相同的 api_key 和 api_key_confirm。登录、退出使用 /admin/api/login 和 /admin/api/logout。子密钥通过 /admin/api/sub-keys 添加或撤销。会话限本进程。设置文件 .dev/cpp/state/端口/settings.json 的权限为 0600，包含从后台创建的明文主密钥和子密钥，不要共享。外部密钥文件内容不写入该文件。
- 配置。/admin/api/global-settings 支持 chunk、mtp_depth、adaptive_mtp、usage_history。按端口持久化，保存的参数在启动时覆盖命令行默认值。模型设置用 PUT /admin/api/models/{id}/settings，支持温度、采样、长度、model_alias、is_default 和 lora_adapter 等字段。/profiles 和 /profile-templates 支持各自的增删改与应用。公开配置用 model:api_name 请求。请求参数优先。
- 适配器。将 adapter_config.json 与 adapters.safetensors 或 adapter_model.safetensors 放入 .dev/cpp/adapters/名称/，刷新模型列表后选择。仅支持普通 MLX 或 PEFT LoRA 的受支持二维线性层，不支持专家矩阵与变体。Qwen3 使用两套合成低秩权重验证输出变化、错误回滚及卸载恢复，未验证真实微调质量。
- 聊天速度。流式请求指定 stream_options.include_usage 后，最后的用量块和非流式结果均包含官方页面读取的速度字段。usage.prompt_tokens_per_second 按未命中的输入 token 数除以首 token 用时估计。usage.generation_tokens_per_second 沿用上游统计方式，按全部输出 token 数除以首 token 后的生成时间。原生 metrics.decode_tps 和调优页按首 token 后新增的 token 数计算，短回答时两种数值会有明显差异。
- 用量。GET /admin/api/usage?range=7d&include_details=true 支持 model 筛选和 today、yesterday、month、7d、30d、90d。usage.sqlite3 保存 400 天内的常规生成聚合值，不写入原始提示词。/admin/api/logs 可查看最近 128 条进程内生成指标。关闭 usage_history 后暂停记录、清空近期记录、隐藏历史，重新开启可以查询既有历史。语音、基准测试、工具和向量端点不计入。能耗为进程归因数据。
- 任务。GET /admin/api/activity 查看运行请求，POST /admin/api/models/{id}/requests/{request_id}/abort 请求中止。流式中止后发送错误和结束标记。控制请求在计算分块和 token 边界处理，不能立即抢占已提交的 Metal 工作。
- 基准。POST /admin/api/bench/start 接收 model_id、prompt_lengths、generation_length 和 context_profile，默认使用上游 code_python 语料。可查询 /admin/api/bench/active、/{bench_id}/results、/{bench_id}/stream。最多 16 个等待任务，DELETE /admin/api/bench/queue/{queue_id} 移除排队项。POST /admin/api/bench/{bench_id}/cancel 取消当前基准并清空等待队列。仅支持单请求本机引擎。每轮结果含首 token、预填充、生成、内存、CPU 和能耗。
- 转换。/admin/api/oq 下的 models、estimate、start、tasks、cancel 和 task 支持部分稠密 Qwen2/3 分组 affine 转换。可用 2、3、4、5、6、8 位，部分敏感层提高位宽。这套策略与官方 OQ、OQe 有差异。已经量化的权重默认拒绝再次转换。显式 allow_requantize 会有损失，实测 Qwen3 从 4 位转为 3 位后能加载，但在首都问题上复述了问题。测试产物已移出模型目录。

## ANE 范围与检查

默认在 M1 Max 上把 MTP 的 mtp.fc_embedding 从 4 位权重解量化为 FP16，使用仓库原有 AppleNeuralEngine 私有接口及 32、128 行的 IOSurface 执行。模型加载时以 129 行输入对照 GPU，比较两种分块的整体相对 L2 误差。误差超过 1% 或编译失败会报错。系统更新可能影响私有接口，--ane off 可以显式使用纯 CPU 与 GPU 路径。

ANE 仅处理草稿模型的一处投影。目标模型仍由 GPU 验证。最后一段提示词的草稿计算在首 token 后发生，因此 ane_prompt_rows 按输入来源划分，不能等同于首 token 前的计算量。温度采样、分数调整、约束解码、深度为零和只生成一个 token 的短请求可以没有 ANE 调用。ane_calls 仅记录实际完成的执行，ane_wall_ms 包含准备数据和同步。固定验证深度可在请求中指定 adaptive_mtp=false 和 mtp_depth=3。动态调度依据实测时延改变验证窗口，窗口大小会影响浮点计算路径。

~~~sh
curl -sS http://127.0.0.1:18092/api/status
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":false}'
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":true}'
~~~

模式切换会清空前缀缓存。将 enabled 设为 false 关闭 ANE。活动模型卸载时释放程序并重置 ANE 计数。

## 原生执行路径

- 贪心 MTP 请求在输出末尾找到 16 到 64 个与输入相同的 token 后，可从原文提议后续 token。候选数仍受 MTP 深度限制。目标模型逐位验收，响应 metrics 中的 lookup_drafted 和 lookup_accepted 分别记录提议数和接受数。
- M1 Max 上，MTP 验证窗口包含 2 至 4 个 token 时，GDN 在一次 Metal 调度中依次递推，保留每一步的 FP32 状态供部分接受时回滚。首次验证时使用独立输入与 MLX 逐步路径比较，输出或状态不一致则沿用逐步路径。共享专家的 8-bit Gate 和 Up 投影在窗口内复用权重，逐个 token 保留原归约顺序。计算图按验证宽度复用。MoE 预填充按 256 个专家计数分组，逆序映射与 top-8 归约融合。HC 仅在 1 至 4 行的小窗口内合并兼容的 5-bit 或 6-bit 投影。更大的输入保留 256 行和 4 行两次独立投影，以保持与 0.8.7 相同的量化矩阵乘法舍入结果。
- 同一窗口内多次命中相同路由专家时，Gate 和 Up 投影将两次命中配对，解包一次 3-bit 权重并分别累加。未配对的命中沿用单行计算，Down 和 top-8 合并顺序不变。
- 在 M1 Max 已处理至少 16,384 个 token 后，目标模型验证按 128 行扩展 K、V 和 QSA 索引存储。注意力只读取当前有效长度，拒绝的草稿行由下一次写入覆盖，前缀快照保持独立。
- M1 Max 从 16,384 的起始位置启用长块 QSA 基数选择，qsa_radix_rows 按层累计处理的查询行数。短块沿用常规选择。
- 设计参考 [Rapid-MLX 的 Qwen4 实现](https://github.com/raullenchai/Rapid-MLX/tree/8436db3c8b20c6d539cf8516c5e9948df52086e3/rapid_mlx)。本地 C++ 与 Metal 实现不依赖 Rapid-MLX 运行时。

### 性能对照

原生吞吐测试默认以第一块提示词预热，最多生成 4 个 token。使用 warmup_mode=none 可以跳过预热。请求不复用前缀，但模型权重、Metal 内核和 PLE 热点行可以驻留。比较冷启动和重复请求时要分开报告。不同分块可能改变舍入。若要检查优化前后逐 token 一致性，应固定输入 ID、分块与 MTP 深度，设置 temperature=0、adaptive_mtp=false、cache_prompt=false、return_token_ids=true。

性能页结果和非流式推理 metrics 中的 depth_counts 依次统计实际提议 0、1、2、3 个候选的轮数。drafted 和 accepted 包含原文查找候选。draft_wall_ms 包含首 token 后补算的提示词草稿，verify_wall_ms 从目标前向开始到完成验收及状态回滚。两项均为主机计时，可能包含排队或等待此前提交的 GPU 任务。磁盘字段 disk_read_bytes、disk_write_bytes 为进程计数差值，系统不提供计数时省略。

### M1 Max 累计实验

在项目根目录执行 `GABBRO_TRIAL=12 make check-kernels MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp` 编译并逐层检查。构建选项只影响本次生成的二进制，切换组别需要重新编译。运行 `make build` 恢复默认路径。

| GABBRO_TRIAL | 累计路径 | 检查重点 |
|---|---|---|
| 0（默认） | 原有 32 行分块、完整 GDN 状态和 CPU 接受判断 | 生产对照 |
| 1 | 3-bit MoE 尾块按实际行数选择 8、16、32 行 | 同一 K 维累加顺序，保留原分组和量化布局 |
| 2 | 在 1 上保留 GDN 最终状态，记录 FP32 更新量及衰减系数，部分接受时重放 | 逐步对照每个可恢复位置 |
| 3 | 在 2 上用 Metal 比较草稿与目标 token，GPU 恢复 GDN、卷积和 PLE 状态 | 逐层比较所有接受长度及纠正 token 的下一步 logits |
| 4 | 在 3 上从路由直方图直接生成 32、16、8 行任务表 | 每个专家按实际负载划分块，按计算块宽度降序排列，保留 Top-8 逆映射 |
| 5 | 在 4 上全接受时复用前向结果 | 检查 30 份 GDN、30 份卷积和 1 份 PLE 数组的对象标识，拒绝时仍回滚 |
| 6 | 在 5 上把接受判断与首层 GDN 回放、卷积恢复合为一次 Metal 调度 | 部分接受时其余 29 层分别在同一内核恢复 GDN 和卷积，PLE 使用已接受区间的视图 |
| 7 | 在 6 上异步提交首层判定及其余 29 层条件恢复 | 先排队再读取接受长度，全接受时跳过状态写入，部分接受时由计算图依赖保证读写顺序 |
| 8 | 在 7 上对照提示词和本次请求已确认的输出，检索 4–64 token 后缀 | 各来源最多回看 32 个匹配位置，等长匹配只提议共同前缀，短于 16 token 时先用 MTP 核对第一个候选 |
| 9 | 在 8 上仅记录各步 FP32 更新量和衰减，延迟生成全接受状态 | 检查紧凑记录长度、首次使用前的未调度状态、回放结果和下一步 logits |
| 10 | 相邻的两个验证窗口在寄存器中衔接 GDN 递推 | 仅在前窗全接受后使用，回滚重放前窗全部记录和当前接受部分，最多合并两窗 |
| 11 | MTP 低命中时根据前两名分差扩展第二分支 | 目标模型先选根，只有备选根获选才在下一窗口验证其子节点 |
| 12 | 首个验证窗口按每层路由概率总和选一个常用专家，跨窗口复用 64 位对齐的 Q3 权重 | 单请求独享，命中走对齐读取，其他专家读取原布局，保留原缩放和累加次序 |

Small-M 只改变已有 M1 Max 分块路径，少于 1,024 行输入的 Prefill 仍走 MLX。GDN 实验适用于 2–4 token 验证窗口。GPU 判定的长度包含窗口首行，纠正 token 在下一轮进入模型。CPU 仍读取结果用于输出、维护位置和 KV/QSA 有效范围。第 3、4 组全接受时仍复制状态。第 5、6 组在提交阶段省去这次复制，前向仍需写出结果。第 6 组会分配首层临时输出，全接受时不会写入或读取临时状态。第 6 组由 CPU 读取长度后才决定是否恢复剩余层。第 7–9 组仍需 CPU 读取长度以选择状态和发送 token，条件执行仍有调度与临时缓冲开销。

第 8、9 组的检索仅限同一请求。哈希检索后逐 token 对照，候选不进入已确认历史。匹配冲突时取共同前缀或回到 MTP，所有草稿仍由目标模型完整词表验证。

第 9 组四步窗口的每层记录为 4 × 32 × 129 个 FP32 数。验证时不写出末步完整状态。全接受路径由下一次消费触发回放，若生成结束则无需物化。部分接受仍在 GPU 上按接受长度异步恢复。记录量不包含原始状态、键、卷积和临时分配，不能用于推算整机带宽或实际峰值内存。

第 10 组保留两窗的键和 FP32 更新记录，跳过中间完整矩阵。第二窗之后如需继续递推，仍要物化合并状态。图回放按前窗和当前窗口长度区分。

第 11 组在三步草稿预算、近期命中积分不高于 −3、前两名 logit 差不超过 1 时，将主路径缩减为两步，给另一个根节点预测一个子节点。分支只操作临时草稿缓存。tree_forks 记录分叉次数，tree_wins 是进入备选路径的次数，tree_hits 是该路径子节点通过目标验证的次数。这些指标单独统计，未走到的备选分支不计入线性窗口的 drafted 和 accepted。

第 12 组将每 16 个 3-bit 权重按 6 字节原数据加 2 字节填充存放。Gate、Up、Down 合计每层 1.5 MiB，40 层共 60 MiB。首窗选择在本次请求内固定，无跨请求共享。对齐读取仍要访问统一内存，不能把缓存容量等同于节省的带宽。

## 内核与数值

在项目根目录运行 `src/gabbro/check-kernels` 检查预填充后的 GDN 输出与全部回滚状态。用 `src/gabbro/check-kernels --cold` 单独检查冷启动路径。用 `src/gabbro/check-kernels --model .dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp` 加载本地权重，比较 40 层在 2、3、4 行窗口的 MoE 输出。

C++ 直接加载 MLX 和 Metal。PLE 从映射文件按行访问，预填充时由 CPU 异步取行，与首层计算重叠。直接映射缓存最多 131072 行。GDN 使用 r8/h16，长文本使用 QSA 72 和排序路由 GEMM 31。D30 vec/prevec 将 3-bit 路由专家解包、Gate/Up、SwiGLU、共享专家及 Down 合并为两次 Metal 调度。D8 图回放按请求、层号和窗口宽度隔离，位置相关注意力和 PLE 数据保持动态。根据验证成本和接受率调度 0 至 3 个草稿，候选词表只用于草稿，目标模型保留完整词表验证。

metrics 包括模型内首 token 时间、Decode 速度、图捕获与回放次数、融合层数、缓存与预取计数、MLX 分配峰值、进程结束时的内存占用、进程 CPU 时间、macOS 进程归因能耗。计时从语言模型推理起算，不含连接、分词和视觉编码。进程归因能耗不代表整机电量。return_token_ids=true 可查看非流式输出的 token ID。浮点路径与旧累计版仍存在分叉，不保证逐 token 等价。

## 构建和边界

~~~sh
src/gabbro/build
~~~

首次构建用 `make build MLX_SDK=/path/to/sdk`。需要 Xcode 的 C++ 和 Metal 编译器、Node.js、npm、原生 MLX SDK（本机使用 0.32.5）、json-c、PCRE2、OpenSSL 3 与 yaml-cpp 0.8。构建脚本复用已有依赖，使用项目内的 .dev/cpp 存放头文件、库和编译缓存。QSA、MoE 与 ANE 内核从仓库源码构建。

语音识别为可选功能。使用 `src/gabbro/build-speech /path/to/whisper.cpp` 构建静态库后重新构建服务，并将 ggml-tiny.bin 放到 .dev/cpp/models 下。
