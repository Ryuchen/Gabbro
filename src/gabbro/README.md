# Gabbro 1.0.0 · M1 Max 本地 C++ 推理服务

[项目首页](../../README.md) · [累计改动与实测](../../README.zh.md)

当前服务面向本机 Mac Studio 的 Apple M1 Max、10 核 CPU、24 核 GPU 和 64 GiB 统一内存。支持 Qwen4-35B-A3B-oQ3e-mtp 和 Qwen4-35B-A3B-oQ4e-mtp。每次处理一个请求，单进程只保留一个活跃模型。启动、分词、视觉编码、预填充、解码和接口处理都不调用 Python。

## 命令行接口

```sh
./gabbro --help
./gabbro serve --help
./gabbro launch list
```

- `serve` 默认监听本机 8000 端口。项目入口默认使用 `.dev/cpp/home/.gabbro`，可用 `--base-path` 或 `GABBRO_BASE_PATH` 覆盖。未配置模型目录时，项目入口会读取 `.dev/cpp/default-model` 和 `.dev/cpp/models`。用 `--model-dir` 指定包含模型子目录的父目录，多个目录用逗号分隔。启动按需加载模型。
- 参数优先于环境变量，环境变量优先于 settings.json。显式的非敏感 CLI 设置会写入该文件。API 密钥和 headless 开关仅在当前进程生效。非回环地址需要启用密钥验证。启用 TLS 后，HTTP 仅绑定 127.0.0.1，HTTPS 使用配置的地址。建议将测试和常用配置分到不同的 `--base-path`。
- `launch list` 只检查工具。执行 `launch TOOL` 会启动对应客户端，某些客户端会在其配置目录中写入服务地址、模型和访问密钥。不要把未信任的文件传给 `--mcp-config`，配置中的 stdio 命令会按需运行。
- `--max-concurrent-requests` 控制等待队列容量。队列清空后的首条文本请求独立执行，完成后按排队顺序合并同一模型的相邻请求，每批最多四条，不等凑批。四条同时到达时，通常首条先返回，后三条合并预填充，再逐条解码。已有前缀、外部草稿、多模态、适配器和超出 2048 的分块走原流程。内存保护使用各档预留量和自定义上限。SSD 保存整个前缀检查点，缓存目录下的 native-v1 与上游分页缓存分开。
- 外部工具的首次安装、登录、权限和交互仍由客户端负责。原生 OpenClaw 集成设置工具配置档，保留用户已有的执行审批策略。MCP 支持 stdio 和 HTTP 请求响应，未覆盖旧版独立 SSE 传输。原生 CLI 并不扩展模型架构支持范围。

重新构建可运行 `src/gabbro/build`。除 metal-cpp 头文件外，构建需要 OpenSSL 3 和 yaml-cpp 0.8，可以通过 `OPENSSL_ROOT`、`YAML_CPP_ROOT` 指向本地前缀。构建脚本只在项目内放置所需文件。运行 `make check MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp` 验证命令、临时服务、推理和跨进程缓存。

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

从完整仓库执行 src/gabbro/build 会先运行 src/gabbro/build-web。首次生成页面需要 Node.js 和 npm，锁定的构建依赖和缓存均保存在 .dev/cpp/web-tools 下。已构建的服务运行时无需 Node.js 或 Python。

## 模型与参数

| 参数 | 行为 |
|---|---|
| --model DIR | 指向受支持的 MLX 权重目录，目录名作为默认模型 ID |
| --register ID=DIR | 可重复指定。按请求中的 model 切换，先卸载再加载，显式路径由启动者提供 |
| --port N | 默认 18092 |
| --chunk N | 预填充分块 32 到 8192，默认 1024。速度优先时至少 2048。分块可能影响浮点舍入和生成序列。 |
| --depth N | MTP 深度上限 0 到 7，默认 3。设为 0 使用单步解码 |
| --ane prompt | 默认。MTP 提示词投影使用 ANE。on 还包括逐步草稿解码，off 完全关闭 |
| --lazy | 首次使用时才加载主模型 |
| --mcp NAME=PORT | 注册本机回环地址下的 /mcp HTTP 服务 |
| --searxng PORT | 使用本机 SearXNG 的 /search JSON 接口 |
| --fetch-host DOMAIN | 允许 /v1/web/fetch 访问该 HTTPS 主机，不跟随跳转。只配置可信公开域名 |
| --native-loop | 兼容旧启动命令，始终进入 C++ |

Qwen4 路径要求 7 个原始 safetensors 分片、40 层、128 个 PLE 分区、3-bit 路由专家、4-bit MTP 路由专家和 6-bit 输出投影。模型发现、注册和加载均检查架构和量化布局。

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
| POST /v1/embeddings | 末位置的归一化隐藏向量，Qwen4 为 2048 维，未针对向量检索训练 |
| POST /v1/rerank | 根据 Qwen4 对 yes 和 no 的条件概率排序 |
| POST /v1/decisions、/v1/systemone | 文字谓词、选择和评分读出，使用单 token 标签 |
| DELETE /api/cache | 清空当前模型的前缀和热点行缓存，不删除已保存的 Responses |

支持 temperature、top_p、top_k、min_p、seed、logit_bias、presence_penalty、frequency_penalty、repetition_penalty、max_tokens、stop。非零温度和分数调整可与 MTP 同用。每个位置只从目标分布抽样一次，下一位置的惩罚只计入已确认的历史。约束解码使用单步路径。聊天默认关闭思考。chat_template_kwargs.enable_thinking 可开启。工具支持 auto、none、required 和指定函数，强制工具模式需关闭思考。工具调用由客户端执行。声明工具时，服务先收集结果再发送结构化调用。

图片通过 chat 的 image_url 或 Responses 的 input_image 传入 base64 data URL，Messages 支持 base64 image。每条请求最多 4 张，HTTP 请求体上限 12 MiB。图像使用 ImageIO 解码为 sRGB，并经过 27 层视觉编码、空间合并及多维旋转位置编码。不读取任意本机文件，也不自动下载远程 URL。聊天还接受 video_url 的 MP4 或 MOV data URL。最多十分钟，每段均匀采样至多八对帧，按两帧卷积及时间戳编码，每个请求合计最多八个视觉片段。视频不提取音轨。

### Qwen4 生成策略

管理页的 Gabbro · M1 Max 面板保存全局配置。生成请求可覆盖下表中的前三类配置及外部草稿开关。GPU 保温按服务配置执行。

| 配置 | 行为 |
| --- | --- |
| `mtp_depth`、`adaptive_mtp`、`mtp_strategy` | 深度 0 关闭草稿，1–7 指定最多提议几行。关闭自适应后按固定深度验证，末尾受剩余输出长度限制。自适应时 `cost` 在当前请求内测量各深度耗时，按接受率估算完成时间。选 `default` 可使用原有吞吐策略。 |
| `burst_decode_mode` | `off` 每轮处理控制请求。其他档位 light、balanced、aggressive 每 50、100、200 ms 或每 64 轮处理一次，先到为准。时间在轮次边界检查，长算子可能延后取消。流式输出仍逐段发送。 |
| `thinking_budget_tokens` | 默认 -1 不限。开启思考的聊天请求中，0 立即关闭思考，正数限制思考内容长度。总输出预算优先，尽量留出结束标记和一个回答 token。请求可用 `thinking_budget_enabled=false` 取消上限。 |
| `mtp_sampling` | 非零温度下，默认 `target` 只用目标分布抽样。内嵌 Lightning MTP 可选 `rejection`，按目标与草稿概率之比接受，否则从正残差抽样。会多消耗随机数，同一种子跨模式不保证同文。 |
| `dflash_enabled` | 默认关闭。开启后外部草稿替代内嵌 MTP，仍由目标模型验证。关闭前缀复用，不支持结构化输出。请求中允许 mtp_depth 为 1–7，7 表示一个已知词元加七个候选位置。目标模型每次验证最多四行，前段接受且额外采样与后一段的首词元一致才继续。 |
| `gpu_keep_warm_interval`、`gpu_keep_warm_idle_window` | 间隔 0 表示关闭。开启时每 0.05–60 秒提交一次小型 Metal 计算。最后一次使用后仅在指定窗口内运行，默认窗口 30 秒，模型卸载后停止。 |

内嵌 MTP 的成本策略在 ANE 可用且启用时可将至少 32 行的共享专家 Gate/Up 送往 ANE。预热和首次编译都会影响短请求的调度。响应中的 `metrics.depth_counts` 按深度从零开始记录执行轮数，内嵌 MTP 深度不超过 3 时返回四项，深度 4–7 和外部草稿返回八项。

外部草稿只适配 [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) 的 BF16 单文件权重。将 `model.safetensors` 放在二进制旁的 `dflash2/` 子目录，项目构建对应 `.dev/cpp/dflash2/model.safetensors`。本机验证的 SHA-256 为 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`。权重加载时转换到 FP16。Rattle 生成 Metal 算子执行草稿注意力、动态卷积、Top-16 和候选重排。草稿根据接受情况在 65,536、81,920 和全词表间切换并补充最近词元。目标模型验证仍使用完整词表。草稿只缓存已确认的目标行。成本策略判断继续生成草稿不划算时，本次请求停止采集隐藏状态，余下输出走单步目标模型。用 `metrics.dflash_active` 查看是否启用过该路径，结合 `drafted` 和 `accepted` 判断收益。

Qwen4 文本请求的输入与输出合计最多 262,144 token（256K，单路生成，输出 8,192 时输入最多 253,952）。实际限制取决于检查点和保存的上下文设置。单次输出最多 8192。cache_prompt=false 绕过前缀缓存。前缀按 token 压缩树找到同一生成模式下最长的已保存快照，包含 GDN、PLE、KV 和草稿状态。直接用 --model 启动时最多保留八个快照，逻辑总量取 2 GiB 和内存预算的 1/16 中较小者。serve 使用配置的上限。写入时还受当前预算余量约束。图片不参与前缀复用。Responses 默认存于进程内，最多 32 条且合计不超过 32 MiB，store=false 关闭当次保存。退出进程后清除。

## 原生接口扩展

- 非流式 Chat 可请求 logprobs=true、top_logprobs=0 至 20。概率取目标模型经惩罚和偏置调整后的 logits，位于温度和截断采样之前。工具和 stop 不支持同时启用此项。
- response_format 支持 text、json_object 和 json_schema 的常见对象子集。字段须全部列入 required，支持嵌套对象、数组、字符串、数字、布尔、null、枚举与常量。使用 PCRE2 约束贪心单步解码。不要同时启用工具、思考、非零温度或 stop。达到长度上限时可能只有部分 JSON。
- GET /v1/audio/voices 列出本机声音。POST /v1/audio/speech 使用 macOS 已安装语音，默认中文，输出 WAV 或原采样率 PCM。没有调用扬声器。POST /v1/audio/process 提供本地音频滤波。
- GET /v1/mcp/servers、/v1/mcp/tools 和 POST /v1/mcp/execute 支持本机 MCP HTTP 的初始化、工具列表和调用，名称使用 server__tool。/v1/web/search 支持 DuckDuckGo、带密钥的 Brave 以及本机 SearXNG。未配置搜索服务时，显式搜索请求默认使用 DuckDuckGo。/v1/web/fetch 只处理明确允许的 HTTPS 主机，返回简单去标签文本。服务不执行模型生成的命令。向已配置的提供方发送请求可能使数据离开本机。
- GET /admin/api/usage 按小时、日期和模型聚合。POST /admin/api/stats/clear 清除当前进程的近期记录和生成计数，保留 SQLite 历史。

## 本机管理及测试

控制台提供模型选择、LoRA、参数、配置保存、下载、单请求压测和用量查询。模型列表随刷新扫描 .dev/cpp/models。下载由管理员手动触发，只收取允许的顶层文件。HF 固定到提交，按元数据验证大小及可用的 SHA-256。ModelScope 下载与重试尚未实测。检查更新可能请求网络。请只加载可信权重。

- 配置与集成。可修改 model_dirs、idle_timeout_seconds、prefill_priority、模型采样参数及部分客户端映射。目录变更会重新扫描，只有托管目录中已卸载、未固定的非默认模型可从面板删除。配方导入和联网获取的最佳设置只应用原生引擎支持的字段。服务重启复用当前程序和启动参数，登录会话失效。
- 桌面集成。项目版默认无权写入桌面客户端目录。显式提供 --desktop-home DIR 后，可从管理页配置或恢复 Claude Desktop。写入操作由管理员触发。会备份已有设置，需手动重启客户端。API 密钥和提供方令牌可能保存在本机配置文件中。
- 模型目录。远端下载和推荐提供 Qwen4-35B-A3B 的 oQ3e-mtp 和 oQ4e-mtp 两种量化版本。提交到本地目录前检查文件和模型结构。
- 上传。HF 仓库创建、LFS basic 上传、提交、任务查询与取消通过本机模拟服务测试。没有真实发布测试，不支持分片 multipart 传输。取消无法撤销服务端已经接收的数据。请核对目标仓库及可见性。
- 评测。单请求准确率队列使用仓库内 13 个非代码数据集，支持进度、取消和逐题结果。HumanEval、MBPP、LiveCodeBench 需要独立的代码执行沙箱，当前未启用。上下文验证会实际预填充并生成一个 token，成功后写入模型设置，受模型上限和可用内存约束。
- ANE。加载 Qwen4 并启用 MTP 后，从 #native 比较关闭、仅预填充和全程使用 ANE 投影。默认输入 1,024 token，最多生成 32 token。每种模式预热一次，正反序各测一次。按总耗时从输出与 GPU 一致的选项中推荐，需手动保存。峰值为原生张量池分配器统计，能量为进程归因值，整机功耗需另测。
- 回归检查。用 Node.js 运行 `node src/gabbro/check-admin.cjs /path/to/Qwen4-35B-A3B-oQ3e-mtp`，测试在 .dev/cpp/tmp 下创建临时服务、独立密钥和桌面目录，结束时清理。每个数据集只抽一题检查执行链路，结果不用于衡量模型质量。
- 菜单栏登录。/admin/auto-login 只接受主密钥，成功后跳转到控制台或聊天页，临时会话有效期一天。兼容入口会从查询参数读取密钥，可能在浏览器历史中留下记录。日常登录建议使用表单。
- 安全与状态。可用 --key-file，也可通过 POST /admin/api/setup-api-key 提交相同的 api_key 和 api_key_confirm。登录、退出使用 /admin/api/login 和 /admin/api/logout。子密钥通过 /admin/api/sub-keys 添加或撤销。会话限本进程。设置文件 .dev/cpp/state/端口/settings.json 的权限为 0600，包含从后台创建的明文主密钥和子密钥，不要共享。外部密钥文件内容不写入该文件。
- 配置。/admin/api/global-settings 支持 chunk、mtp_depth、adaptive_mtp、usage_history。按端口持久化，保存的参数在启动时覆盖命令行默认值。模型设置用 PUT /admin/api/models/{id}/settings，支持温度、采样、长度、model_alias、is_default 和 lora_adapter 等字段。/profiles 和 /profile-templates 支持各自的增删改与应用。公开配置用 model:api_name 请求。请求参数优先。
- 适配器。将 adapter_config.json 与 adapters.safetensors 或 adapter_model.safetensors 放入 .dev/cpp/adapters/名称/，刷新模型列表后选择。仅支持普通 MLX 或 PEFT LoRA 的受支持二维线性层，不支持专家矩阵与变体。
- 聊天速度。流式请求指定 stream_options.include_usage 后，最后的用量块和非流式结果均包含官方页面读取的速度字段。usage.prompt_tokens_per_second 按未命中的输入 token 数除以首 token 用时估计。usage.generation_tokens_per_second 沿用上游统计方式，按全部输出 token 数除以首 token 后的生成时间。原生 metrics.decode_tps 和调优页按首 token 后新增的 token 数计算，短回答时两种数值会有明显差异。
- 用量。GET /admin/api/usage?range=7d&include_details=true 支持 model 筛选和 today、yesterday、month、7d、30d、90d。usage.sqlite3 保存 400 天内的常规生成聚合值，不写入原始提示词。/admin/api/logs 可查看最近 128 条进程内生成指标。关闭 usage_history 后暂停记录、清空近期记录、隐藏历史，重新开启可以查询既有历史。语音、基准测试、工具和向量端点不计入。能耗为进程归因数据。
- 任务。GET /admin/api/activity 查看运行请求，POST /admin/api/models/{id}/requests/{request_id}/abort 请求中止。流式中止后发送错误和结束标记。控制请求在计算分块和 token 边界处理，不能立即抢占已提交的 Metal 工作。
- 基准。POST /admin/api/bench/start 接收 model_id、prompt_lengths、generation_length 和 context_profile，默认使用上游 code_python 语料。可查询 /admin/api/bench/active、/{bench_id}/results、/{bench_id}/stream。最多 16 个等待任务，DELETE /admin/api/bench/queue/{queue_id} 移除排队项。POST /admin/api/bench/{bench_id}/cancel 取消当前基准并清空等待队列。仅支持单请求本机引擎。每轮结果含首 token、预填充、生成、内存、CPU 和能耗。

## ANE 范围与检查

默认在 M1 Max 上把 MTP 的 mtp.fc_embedding 从 4 位权重解量化为 FP16，使用仓库原有 AppleNeuralEngine 私有接口及 32、128 行的 IOSurface 执行。模型加载时以 129 行输入对照 GPU，比较两种分块的整体相对 L2 误差。误差超过 1% 或编译失败会报错。系统更新可能影响私有接口，--ane off 可以显式使用纯 CPU 与 GPU 路径。

内嵌 MTP 使用 ANE 草稿嵌入投影。DFlash2 在 prompt 模式下异步执行预填充的上下文投影和五层合并 KV 投影，在 on 模式下也处理已确认的解码行。off 模式使用 Metal。dflash_segments 记录目标模型实际执行的验证段数，dflash_width 为最后一次草稿词表的有效行数。ane_flash_calls 记录 DFlash2 投影的分块提交数，ane_flash_payload 和 ane_flash_bytes 分别按有效行和填充分块统计 FP16 输入输出字节数，均非硬件 DRAM 计数。目标模型仍由 GPU 验证。最后一段提示词的草稿计算在首 token 后发生，因此 ane_prompt_rows 按输入来源划分，不能等同于首 token 前的计算量。约束解码、深度为零和只生成一个 token 的短请求可以没有 ANE 调用。ane_calls 包含外部草稿分块，ane_wall_ms 仅计内嵌投影的同步调用，不代表硬件忙碌时间。固定验证深度可在请求中指定 adaptive_mtp=false 和 mtp_depth=3。动态调度依据实测时延改变验证窗口，窗口大小会影响浮点计算路径。

~~~sh
curl -sS http://127.0.0.1:18092/api/status
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":false}'
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":true}'
~~~

模式切换会清空前缀缓存。将 enabled 设为 false 关闭 ANE。活动模型卸载时释放程序并重置 ANE 计数。

## 原生执行路径

- 内置 MTP 在 GPU 上生成候选，只有目标端抽样、更新请求状态并报告结果。成本调度在取得窗口耗时后，用草稿的最大概率估计继续扩展的收益，同时比较整窗和串行的预期耗时。概率计算排除词表对齐的填充项。固定深度不根据概率提前缩短窗口。
- 贪心 MTP 请求在输出末尾找到 16 到 64 个与输入相同的 token 后，可从原文提议后续 token。候选数仍受 MTP 深度限制。目标模型逐位验收，响应 metrics 中的 lookup_drafted 和 lookup_accepted 分别记录提议数和接受数。
- M1 Max 上，MTP 验证窗口包含 2 至 4 个 token 时，GDN 在一次 Metal 调度中依次递推，保留每一步的 FP32 状态供部分接受时回滚。预填充使用原生 Metal 的八行分块 GDN。单步生成和验证采用相同的 FP32 归约顺序，每个 SIMD 通道负责连续四个键分量。共享专家的 8-bit Gate 和 Up 投影在窗口内复用权重，逐个 token 保留原归约顺序。计算图按验证宽度复用。MoE 预填充与 Decode 共用 Metal Top-8 选择，按 FP16 概率和专家编号排序。预填充从 16 行开始按 256 个专家计数分组，逆序映射与 Top-8 归约融合。主模型和草稿模型的路由专家投影均使用原生 Metal。少于 128 行时使用向量点积，从 128 行开始按专家生成至多 32 行的计算块。Gate 和 Up 按路由直接读取原始输入。目标模型未加载 LoRA 时，HC 在 1 至 4 行窗口内融合归一化和投影。更大的输入保留独立投影。
- 同一窗口内多次命中相同路由专家时，Gate 和 Up 投影将两次命中配对，解包一次 3-bit 权重并分别累加。未配对的命中沿用单行计算，Down 和 top-8 合并顺序不变。
- 在 M1 Max 已处理至少 16,384 个 token 后，目标模型验证按 128 行扩展 K、V 和 QSA 索引存储。注意力只读取当前有效长度，拒绝的草稿行由下一次写入覆盖，前缀快照保持独立。
- QSA 每四个 token 构成一个键块。完整块超过 512 个时，Metal 内核按分数做基数选择，同分时优先保留位置靠后的块。起始位置至少为 2,048 且窗口至少为 16 行时，按分数和块编号升序输出索引，其余窗口生成因果掩码。qsa_radix_rows 统计主模型非静态路径进入选择阶段的查询行数，按层累计。
- 设计参考 [Rapid-MLX 的 Qwen4 实现](https://github.com/raullenchai/Rapid-MLX/tree/8436db3c8b20c6d539cf8516c5e9948df52086e3/rapid_mlx)。本地 C++ 与 Metal 实现不依赖 Rapid-MLX 运行时。

### 性能对照

原生吞吐测试默认以第一块提示词预热，最多生成 4 个 token。使用 warmup_mode=none 可以跳过预热。请求不复用前缀，但模型权重、Metal 内核和 PLE 热点行可以驻留。比较冷启动和重复请求时要分开报告。不同分块可能改变舍入。若要检查优化前后逐 token 一致性，应固定输入 ID、分块与 MTP 深度，设置 temperature=0、adaptive_mtp=false、cache_prompt=false、return_token_ids=true。

性能页结果和非流式推理 metrics 中的 depth_counts 依次统计实际提议 0、1、2、3 个候选的轮数。drafted 和 accepted 包含原文查找候选。draft_wall_ms 包含首 token 后补算的提示词草稿，verify_wall_ms 从目标前向开始到完成验收及状态回滚。两项均为主机计时，可能包含排队或等待此前提交的 GPU 任务。磁盘字段 disk_read_bytes、disk_write_bytes 为进程计数差值，系统不提供计数时省略。

## 内核与数值

在项目根目录运行 `src/gabbro/check-kernels` 检查预填充后的 GDN 输出与全部回滚状态。用 `src/gabbro/check-kernels --cold` 单独检查冷启动路径。用 `src/gabbro/check-kernels --model .dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp` 加载本地权重，比较 40 层在 2、3、4 行窗口的 MoE 输出。

C++ 直接调用 Metal。Qwen4 的 PLE 表通过只读文件映射按需读取，CPU 异步取行与首层计算重叠。热点缓存最多保存 131072 行（含行索引和对齐共 11 MiB）。冷请求可能触发随机读盘。GDN 使用 r8/h16，长文本使用 QSA 72 和按专家分组的 Metal GEMM。D30 vec/prevec 将 3-bit 路由专家解包、Gate/Up、SwiGLU、共享专家及 Down 合并为两次 Metal 调度。D8 图回放按请求、层号和窗口宽度隔离，位置相关注意力和 PLE 数据保持动态。根据验证成本和接受率调度 0 至 3 个草稿，候选词表只用于草稿，目标模型保留完整词表验证。

metrics 包括模型内首 token 时间、Decode 速度、图捕获与回放次数、融合层数、缓存与预取计数、原生张量池分配峰值、进程结束时的内存占用、进程 CPU 时间、macOS 进程归因能耗。计时从语言模型推理起算，不含连接、分词和视觉编码。进程归因能耗不代表整机电量。return_token_ids=true 可查看非流式输出的 token ID。浮点路径与旧累计版仍存在分叉，不保证逐 token 等价。

## 模型内存与卸载

`GET /api/status` 中的 `mlx_bytes` 是活跃的原生张量池分配，`mlx_cache_bytes` 是原生张量池可复用的缓冲，`footprint_bytes` 是 macOS 统计的进程内存足迹，读取失败时为 `null`。这些数字存在重叠。卸载后可检查前两项和 `cached_tokens` 是否归零。框架、分配器和系统缓存仍可能驻留，进程足迹不会归零。

切换前先解析目标分词器。此步骤失败时保留原模型。随后释放原模型再加载目标权重，避免同时驻留两套大模型。若加载权重时失败，服务保留空闲状态，原模型需要重新加载。

状态中的 `memory_budget_bytes` 取 Metal 建议工作集和已启用的 `--memory-guard-gb` 阈值（GiB）中的最小值。`memory_headroom_bytes` 为预算减去原生张量池活跃分配，最小为零。`ple_resident_bytes` 是 CPU 热点行缓存的分配容量，不计入原生张量池活跃分配，也不包含系统可回收的映射页。`prefix_logical_bytes` 是内存前缀快照的逻辑大小，快照可能共享底层张量，不能再与活跃分配相加。

可回收的张量池缓存超过余量时清空。使用 `serve --memory-guard off` 可关闭超限拒绝，缓存和上下文探测仍使用预算。服务会在权重批次或分片求值后、模型初始化完成时、预填充分块和生成循环中检查。单次分配可在下个检查点之前超过阈值，此选项无法限制整个进程的 RSS，也不能保证系统不发生交换。加载超限时会释放未完成的模型并清理张量池缓存。

## 构建和边界

~~~sh
src/gabbro/build
~~~

首次构建用 `make build METAL_CPP=/path/to/metal-cpp`。需要 Xcode 的 C++ 和 Metal 编译器、Node.js、npm、Apple metal-cpp 头文件、CMake、PCRE2、OpenSSL 3 与 yaml-cpp 0.8。构建脚本复用已有依赖，使用项目内的 .dev/cpp 存放头文件、库和编译缓存。QSA、MoE 与 ANE 内核从仓库源码构建。

### Qwen4 MoE 文本推理

[模型配置](../../engine/layers/model_config.rt)和[分片读取](../../engine/layers/weight_read.rt)决定权重格式与布局。[分词器](../../engine/layers/bpe_merge.rt)按词表优先级合并字节，[对话模板](../../engine/layers/chat_tokens.rt)安排特殊词元。[流式解码](../../engine/layers/text_flush.rt)保留不完整的 UTF-8 字符和可能匹配停止字符串的后缀。宿主负责 JSON、文件映射、PCRE2 匹配和输出回调。

模型执行顺序由 [Rattle 计划](../../engine/layers)定义。[weight_schedule.rt](../../engine/layers/weight_schedule.rt) 安排主干和 MTP 权重准备，[model_pass.rt](../../engine/layers/model_pass.rt) 与 [layer.rt](../../engine/layers/layer.rt) 安排整图和逐层执行。[decode_round.rt](../../engine/layers/decode_round.rt) 控制提案、目标模型验证和词元交付。

[图执行计划](../../engine/layers/graph_lower.rt)选择整图执行或逐节点回放，按最后一次读取和 Metal 屏障安排工作区复用。[采样计划](../../engine/layers/sample_token.rt)负责候选排序、截断和随机抽样。[生成状态](../../engine/layers/generation_commit.rt)按已接受的词元恢复缓存并释放检查点。

[weight_pack.rt](../../engine/layers/weight_pack.rt) 决定 GDN、MoE 和 HC 的打包顺序与视图偏移。[expert_arguments.rt](../../engine/layers/expert_arguments.rt) 绑定专家输入，[lora_program.rt](../../engine/layers/lora_program.rt) 安排 LoRA 的两次投影。[row_program.rt](../../engine/layers/row_program.rt) 按行数复用投影、嵌入和门控算子的执行计划。

[graph_visit.rt](../../engine/layers/graph_visit.rt) 在捕获时检查输入别名和连通性，[graph_replay.rt](../../engine/layers/graph_replay.rt) 校验输入形状和类型，并解析张量与常量槽位。[snapshot_slots.rt](../../engine/layers/snapshot_slots.rt) 统一快照计数和读写字段。[bpe_heap.rt](../../engine/layers/bpe_heap.rt) 维护分词候选队列，[grammar_schema.rt](../../engine/layers/grammar_schema.rt) 和 [grammar_token.rt](../../engine/layers/grammar_token.rt) 控制结构化输出。

[GPU 函数体](../../engine/kernels)和[调度函数](../../engine/dispatch.rt)经 Rattle-Metal 生成 Metal 源码和宿主调用。[接口声明](../../engine/dispatch.json)描述参数和入口，[模型常量](../../engine/constants.rt)提供模型规格、权重文件名和分词规则。[encode_plan.rt](../../engine/layers/encode_plan.rt) 决定每步绑定顺序和屏障。C++ 保管张量、模型映射和命令队列，Objective-C++ 对接 ANE 和 IOSurface。修改生成输入后按[构建文档](../../docs/TESTING.md#rattle-生成代码)更新产物。

### Decode 静态执行计划

目标模型使用单行 Decode 和 2–4 行 MTP 验证。每种窗口首次使用时编译 Metal 管线，后续复用网格、线程组和缓冲区绑定顺序。每个 Metal 子计划通过一个 `gbr::Primitive` 提交到主干所在的 Metal 编码器，输出阶段无需跨队列等待。权重和输入在执行时绑定，切换模型时不会在计划中保留旧权重。

- `cpp/metal_plan.h` 按线程、GPU 流和布局字节数复用 Metal 私有工作区。算子临时区为 98,560 字节，整层计划在其后追加按 256 字节对齐的中间张量，屏障保护跨调度读写。输出、GDN 历史、KV 缓存和验证检查点继续使用独立张量。
- `cpp/gdn.h` 复用卷积、FP32 递推和输出门控的 Metal 源码。`cpp/metal_projection.h` 实现组大小为 64 的 4、5、6、8 位投影。`cpp/gdn_prompt.h` 在预填充阶段按八行求解下三角系统，每个 SIMD 组持有八个值通道的 FP32 状态。完整块和尾块分别编译，共用相同的衰减与累加顺序。LoRA 投影仍通过原权重接口执行。
- `cpp/verify.h` 在一次计划中执行 Top-8 路由、专家 Gate/Up 和 Down 归约。`cpp/hc_decode.h` 按三个投影的位宽组合缓存 HC 管线。`cpp/hc.h` 单独调度残差写回。
- `cpp/graph.h` 在首次执行时记录固定形状的计算。后续执行把完全由 Metal 计划构成的子图合为一个 Primitive，权重作为输入绑定。30 个 GDN 层各自合并两段 HC、五个投影、衰减与 beta、递推、路由和专家计算。验证时把各行状态和卷积投影输出到计划之外，按实际接受长度回滚。
- 10 个注意力层使用两段静态计划。前段生成 HC 注入系数、Q/K/V 和 QSA 索引投影，后段执行输出投影、残差和 MoE。两段之间按当前位置更新缓存、计算掩码并执行注意力。KV 和索引按 128 行扩容，只有可独占的连续缓冲区允许原位写入，前缀快照保留旧数据。
- `cpp/attention_ops.h` 对 128 和 256 维头执行 FP32 RMSNorm，按 FP16 边界舍入，文本 RoPE 只旋转前 64 维。查询归一化直接从交错的查询和门控投影中读取每头前 256 个元素，按头和窗口位置写出，省去独立的布局拷贝。输出转置和 Sigmoid 门控共用一次调度。
- `cpp/qsa.h` 使用 8×8 FP32 SIMD 矩阵计算四个索引头的点积，按头累加正值，再选 512 个完整块。掩码还包括当前行可见的未满块。分数和掩码的行跨度取自页容量，可见范围由运行时位置决定。
- `cpp/metal_attention.h` 实现 16 个查询头共享 2 个 KV 头的在线 Softmax。长度小于 1,024 时直接归约。更长的序列先保存 FP16 部分输出、FP32 最大值和权重和，再按固定次序归约。分区数影响舍入，升级参考 SDK 后应运行 `make check-kernels` 验证边界。
- `cpp/registry.h` 把模型权重和预处理后的归一化参数登记到 Metal 命令队列的驻留集合，卸载模型时移除。按需映射的 PLE 表仍由 CPU 读取。
- `cpp/metal_plan.h` 为常用的 FP16 激活形状保留两个槽位。其他输出和两个槽位都在使用时的输出，按形状和类型在同一串行队列中复用临时缓冲区。仍有引用的张量和切片独占其槽位。双阶段注意力的临时 Metal 缓冲区由流内各层共用。私有工作区不计入原生张量池活跃分配，比较内存时另看进程足迹。
- `Session::forward` 在各层计划就绪后，为单个会话的每种窗口记录从词嵌入到第 40 层隐藏状态的执行图。每步重新绑定 token、位置、已解包的 PLE 行、卷积状态、GDN 状态和 KV、索引页。页扩容时走逐层路径，容量、归约分区或稀疏模式变更后重新记录。验证窗口同时导出 PLE 和 GDN 检查点，以支持部分接受。
- `cpp/embedding.h` 在一次 Metal 调度中读取每组 64 个元素的 8 位词嵌入，解量化后写入四路隐藏状态。CPU 仍按需读取 PLE 行，GPU 按每组 32 个元素解包 4 位数据，保留 BF16 舍入，再转成 FP16 乘以缩放系数。
- `cpp/ple.h` 复用 Metal 投影，合并查询和键的 FP32 归一化，以 FP16 计算门控点积。√2048 作为 FP16 张量传入，避免编译器将常量除法改写成乘以舍入后的倒数。时序卷积以 3 行为间隔读取四个位置，同时输出前 9 行历史和当前窗口，部分接受时按接受长度截取下一轮历史。
- `cpp/qsa.h` 对索引缓存中每四行的 128 维键做 FP32 均值，再转为 FP16 进入归一化。池化按页容量执行，当前可见的完整块由评分和掩码逻辑限定。窗口超过四行时，每个 SIMD 组处理 8 × 8 个查询和键块组合，在寄存器中依次累加四个头的非负分数。
- 整模回放使用 Gabbro 的计算图、张量、共享内存池和 Metal 命令队列。CPU 读取与 GPU 解包 PLE 行、最终词表投影及采样在图外。Prefill、视觉、LoRA 和草稿模型不使用该整模回放。

### MTP 草稿模型

DMTP 适用于未加载适配器的 Qwen4-35B-A3B 文本模型，主权重需包含 MTP。将 [Piggy12 的 BF16 草稿](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) 中的 `model.safetensors` 放到服务可执行文件旁的 `dmtp/` 目录。该文件与 DFlash2 草稿不兼容。单个请求设置 `dmtp_enabled=true`，与 `dflash_enabled=true` 互斥，输入和输出合计不超过 262144 词元。

DMTP 的 `mtp_depth` 范围为 2–7，默认 7。指定 `adaptive_mtp=false` 使用固定深度。开启自适应后，先分别采样原生 MTP 和 DMTP，依据每轮耗时除以实际输出词元数的移动平均值选路，定期重测另一条路线。剩余候选空间不足四个时自适应优先使用 MTP。指标 `dmtp_rounds` 和 `mtp_rounds` 记录 DMTP 请求内两条路线各自提出候选的轮数。两条路线共用已确认的历史，验证只提交连续匹配前缀和目标模型的下一个词元。DMTP 为纯 Metal 路径，按目标模型最后一层的完整上下文保存末层 KV。

普通文本生成的草稿窗口为 1–4 行。每次将主模型已接受的 token 和隐藏状态写入持久草稿缓存，后续猜测只写临时分支。草稿位置由 `draft_offset` 和当前分支长度决定，不能复用主模型上一步的 RoPE 位置。多行输入直接按原始行跨度更新 KV 和索引。

- `cpp/draft_projection.h` 先分别归一化词嵌入和隐藏状态。草稿宽投影从第 3 行开始使用 4 位 SIMD 矩阵乘法，每个 SIMD 组处理相隔 512 列的 128 列分段，按组号累加 FP32 部分和。窗口内的每个 token 有四路隐藏状态，所以单 token 的隐藏投影也使用矩阵路径。
- `cpp/draft_hc.h` 保留草稿模型每次投影、激活和四路归约的 FP16 舍入位置。直接套用主模型保留 FP32 中间值的混合层会改变草稿 logits。
- `cpp/verify.h` 对单行路由使用 GEMV，多行路由沿输入维度分 16 段。Top-8 选择、共享专家和最终归约共用主模型的内核结构。路由专家按草稿的 4 位格式解包，主模型按权重格式使用 3 位或 4 位。
- `cpp/metal_head.h` 按原词表顺序处理前 65,536 或 81,920 行，并直接读取近期出现的额外词表行。低接受率时覆盖全部 248,320 行。主模型验证始终使用完整词表。
- 主模型和草稿模型的文本预填充都使用原生词嵌入。PLE 在 GPU 解包、归一化、门控和卷积。超过四行时只保留最后九行历史，临时张量随请求释放。主模型和草稿模型的常规量化投影共用 `cpp/affine_rows.h` 和 `cpp/prompt_gemm.h`，支持 2、3、4、5、6、8 位权重。验证窗口保持单行向量乘法的归约顺序。预填充短窗口按输入宽度和行数选择向量或矩阵乘法，长窗口使用 32 × 32 输出块，按固定顺序归约 FP32 分段和。未加载 LoRA 的文本路径中，主模型和草稿模型的路由投影、SwiGLU、Top-8 加权归约与共享专家门控均使用 Metal。1 至 4 行的短预填充复用 Decode 的向量注意力内核。更长的文本预填充按形状和掩码选择原生分段、分块或索引注意力内核。视觉、LoRA 和 ANE 分支也共用原生张量和调度器。

### 单请求 Decode 剖析

先运行 `make build`，然后在仓库根目录执行以下命令。独立诊断程序使用固定的合成提示、贪心采样和四步预热，不启动服务。`--reference` 仅在诊断程序中通过未融合的原生路径计算最后的 HC、词表投影和 argmax，用于同一构建内的比较。Metal 方法拦截只链接到诊断进程。

```sh
src/gabbro/profile-decode "$MODEL" 258 32 > .dev/cpp/normal.tsv
.dev/cpp/profile-decode "$MODEL" 258 32 --reference > .dev/cpp/reference.tsv
```

- `step` 行依次给出步号、输出 token、总耗时和主干构图耗时（ms）、进程内存足迹和读盘量（字节）、进程能耗（mJ）和 CPU 时间（ms）。进程能耗无法代表整机电量。
- `buffer` 行依次给出步号、提交和 GPU 开始及结束时间（秒）、绑定权重的逻辑字节数、管线名和权重名。默认调度按步合并 GPU 时间区间取并集。同一静态计划中的多次调度可能共用缓冲区，同一行包含多个管线时只能整体计时。
- 逻辑带宽用权重字节数除以执行时间。路由专家按 8/256 折算，词嵌入按一行折算。该估算忽略激活、缓存复用和物理重读，无法表示 DRAM 实测流量。对比前检查两次的 token 序列和读盘量。

运行 `src/gabbro/profile-decode "$MODEL" --projections` 可隔离词表、Attention Q/O 和 GDN QKV/输出投影。每组遍历所有对应层，先把每行 FP16 结果与单行调用逐字节比较，再连续执行约一秒。输入为固定合成激活，权重来自实际模型。此模式独立于服务，使用 macOS 的 IOReport 接口，缺少相应字节计数器时会报错。

`projection` 行依次给出算子、行数、每轮矩阵数、轮数、单调时钟起止纳秒、进程读盘字节、整机 DRAM 读写字节和 GPU DRAM 读写字节。将 GPU 读写量之和除以轮数可得到每轮流量。GPU 计数已包含在整机计数内，包含其他应用的活动。应关闭其他 GPU 负载，检查读盘量，并分开报告隔离投影和完整请求结果。

### INT8 KV Cache

文本生成请求可传 `"kv_cache_bits": 8`，省略或传 16 使用 FP16。每个 K/V 头按 32 个值一组存有符号 INT8 和 FP16 scale，256 维从 512 字节变为 272 字节。Attention 读取时直接在 Metal 内核中还原参与计算的元素。完整首个 2048 行提示块直接使用本轮 FP16 投影，后续读取已写入的 INT8。QSA 索引和 GDN 状态保持原精度。量化有损，可能改变输出。INT8 请求不读写 FP16 的 RAM 和 SSD 前缀快照。索引池化版也使用新的磁盘缓存标识，旧版快照不会命中。
