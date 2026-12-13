# M1 Max 本地 C++ 推理服务

当前服务面向本机 Mac Studio 的 Apple M1 Max、10 核 CPU、24 核 GPU 和 64 GiB 统一内存。已实测 Qwen4-35B-A3B-oQ3e-mtp。每次处理一个请求，单进程只保留一个活跃模型。启动、分词、视觉编码、预填充、解码和接口处理都不调用 Python。

## 启动与检查

在仓库根目录或独立包的 Qwen4-Native 目录运行以下命令。模型默认位于 /Volumes/T1000/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp 。程序只读已有文件，不会下载权重或执行模型附带的代码。

~~~sh
local/m1max/serve
~~~

本地控制台位于 http://127.0.0.1:18092/admin ，支持查看资源、管理模型、清空前缀和 PLE 热点缓存、测试文字或图片。客户端 API 地址为 http://127.0.0.1:18092/v1 。另开终端可执行以下检查。

~~~sh
local/m1max/check-native
curl -sS http://127.0.0.1:18092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-oQ3e-mtp","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":64,"temperature":0}'
~~~

按 Ctrl-C 结束前台进程。服务只绑定 IPv4 回环地址，不配置系统常驻任务。默认无密钥，只适用于可信单用户本机，不要把端口代理到共享网络。可通过 --key-file FILE 读取 16 至 1024 字符的密钥首行，API 使用 Bearer 或 x-api-key，控制台只在当前页内存中保存密钥。控制台允许同源请求。

## 模型与参数

| 参数 | 行为 |
|---|---|
| --model DIR | 指向同一架构、量化布局和文件命名的权重，目录名作为默认模型 ID |
| --register ID=DIR | 可重复指定。按请求中的 model 切换，先卸载再加载，注册路径只能由启动者提供 |
| --port N | 默认 18092 |
| --chunk N | 预填充分块 32 到 1024，默认 1024 |
| --depth N | MTP 深度上限 0 到 3，默认 3。设为 0 使用单步解码 |
| --ane prompt | 默认。MTP 提示词投影使用 ANE。on 还包括逐步草稿解码，off 完全关闭 |
| --lazy | 首次使用时才加载主模型，适合前端转发进程 |
| --speech-model FILE | 默认使用包内 .dev/cpp/models/ggml-tiny.bin |
| --peer MODEL=PORT | 将指定模型的推理请求转发到另一台本机回环服务，需要其注册相同模型 ID |
| --mcp NAME=PORT | 注册本机回环地址下的 /mcp HTTP 服务 |
| --searxng PORT | 使用本机 SearXNG 的 /search JSON 接口 |
| --fetch-host DOMAIN | 允许 /v1/web/fetch 访问该 HTTPS 主机，不跟随跳转。只配置可信公开域名 |
| --native-loop | 兼容旧启动命令，始终进入 C++ |

模型加载器要求 7 个原始 safetensors 分片、40 层、128 个 PLE 分区、3-bit 路由专家、4-bit MTP 路由专家和 6-bit 输出投影。注册功能以同一份权重的两个名称验证。机器上没有第二套完整的兼容权重。尚未支持其他模型家族或官方跨机调度。

## 接口范围

下表覆盖当前仓库 omlx/server.py 直接声明的推理路由。不同接口的可选参数和协议事件只覆盖下面的本机需求。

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
| POST /v1/embeddings | Qwen4 末位置的 2048 维归一化隐藏向量，未针对向量检索训练 |
| POST /v1/rerank | 根据 Qwen4 对 yes 和 no 的条件概率排序 |
| POST /v1/decisions、/v1/systemone | 文字谓词、选择和评分读出，使用单 token 标签 |
| DELETE /api/cache | 清空当前模型的前缀和热点行缓存，不删除已保存的 Responses |

支持 temperature、top_p、top_k、min_p、seed、logit_bias、presence_penalty、frequency_penalty、repetition_penalty、max_tokens、stop。非零温度或分数调整走单步采样。聊天默认关闭思考。chat_template_kwargs.enable_thinking 可开启。工具支持 auto、none、required 和指定函数，强制工具模式需关闭思考。工具调用由客户端执行。声明工具时，服务先收集结果再发送结构化调用。

图片通过 chat 的 image_url 或 Responses 的 input_image 传入 base64 data URL，Messages 支持 base64 image。每条请求最多 4 张，HTTP 请求体上限 12 MiB。图像使用 ImageIO 解码为 sRGB，并经过 27 层视觉编码、空间合并及多维旋转位置编码。不读取任意本机文件，也不自动下载远程 URL。聊天还接受 video_url 的 MP4 或 MOV data URL。最多十分钟，每段均匀采样至多八对帧，按两帧卷积及时间戳编码，每个请求合计最多八个视觉片段。视频不提取音轨。聊天 input_audio 接受 base64 音频，使用 Whisper 转成文本后交给语言模型。

单次请求最多 16384 个输入与输出 token，单次输出最多 8192。cache_prompt=false 绕过前缀缓存。只保留最近一次文本预填充的完整状态，按相同前缀和生成模式恢复，图片不参与前缀复用。Responses 默认存于进程内，最多 32 条且合计不超过 32 MiB，store=false 关闭当次保存。退出进程后清除。

## 原生接口扩展

- 非流式 Chat 可请求 logprobs=true、top_logprobs=0 至 20。概率取目标模型经惩罚和偏置调整后的 logits，位于温度和截断采样之前。工具和 stop 不支持同时启用此项。
- response_format 支持 text、json_object 和 json_schema 的常见对象子集。字段须全部列入 required，支持嵌套对象、数组、字符串、数字、布尔、null、枚举与常量。使用 PCRE2 约束贪心单步解码。不要同时启用工具、思考、非零温度或 stop。达到长度上限时可能只有部分 JSON。
- GET /v1/audio/voices 列出本机声音。POST /v1/audio/speech 使用 macOS 已安装语音，默认中文，输出 WAV 或原采样率 PCM。没有调用扬声器。POST /v1/audio/transcriptions 接收 multipart 的 file、language、prompt、response_format 和 stream，支持 text、json、verbose_json 和分段 SSE。最长十分钟。POST /v1/audio/process 使用 model=native-filter 对上传音频做高通和峰值调整，输出 16 kHz 单声道 WAV。
- WebSocket /v1/audio/transcriptions/realtime 接收 start、16 kHz 单声道 PCM16 二进制帧和 stop。每八秒或结束时提交一段。/v1/realtime 接收 24 kHz 单声道 PCM16，支持 session.update、input_audio_buffer.append、clear、commit 和 response.create。语音回答由 Whisper、Qwen4 和系统语音合成串联完成，先输出文字，再输出语音。此连接占用单请求进程，暂不支持打断、自动断句和实时工具调用。
- GET /v1/mcp/servers、/v1/mcp/tools 和 POST /v1/mcp/execute 支持本机 MCP HTTP 的初始化、工具列表和调用，名称使用 server__tool。/v1/web/search 需要先配置本机 SearXNG。/v1/web/fetch 只处理明确允许的 HTTPS 主机，返回简单去标签文本。未配置时不联网，不执行模型生成的命令。向已配置的提供方发送请求可能使数据离开本机。
- GET /admin/api/usage 返回最近 128 条常规生成指标，不保存问题正文。/admin/api/stats、/admin/api/server-info、/admin/api/models、/admin/api/cluster/runtime 用于查询进程及模型。POST /admin/api/stats/clear 清除请求历史和生成计数。GET 或 POST /admin/api/global-settings 可读写 chunk、mtp_depth 和 adaptive_mtp。设置只在当前进程生效。
- 仅有手动配置的本机模型路由。转发支持流式响应，工作进程须自行配置模型。不能将启用密钥的工作进程作为无密钥的转发目标，客户端密钥不转发。暂不跨进程查询历史响应。

## ANE 范围与检查

默认在 M1 Max 上把 MTP 的 mtp.fc_embedding 从 4 位权重解量化为 FP16，使用仓库原有 AppleNeuralEngine 私有接口及 32、128 行的 IOSurface 执行。模型加载时以 129 行输入对照 GPU，比较两种分块的整体相对 L2 误差。误差超过 1% 或编译失败会报错。系统更新可能影响私有接口，--ane off 可以显式使用纯 CPU 与 GPU 路径。

ANE 仅处理草稿模型的一处投影。目标模型仍由 GPU 验证。最后一段提示词的草稿计算在首 token 后发生，因此 ane_prompt_rows 按输入来源划分，不能等同于首 token 前的计算量。温度采样、分数调整、约束解码、深度为零和只生成一个 token 的短请求可以没有 ANE 调用。ane_calls 仅记录实际完成的执行，ane_wall_ms 包含准备数据和同步。固定验证深度可在请求中指定 adaptive_mtp=false 和 mtp_depth=3。动态调度依据实测时延改变验证窗口，窗口大小会影响浮点计算路径。

~~~sh
curl -sS http://127.0.0.1:18092/api/status
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":false}'
curl -sS http://127.0.0.1:18092/api/ane -H 'Content-Type: application/json' -d '{"enabled":true,"prompt_only":true}'
~~~

模式切换会清空前缀缓存。将 enabled 设为 false 关闭 ANE。活动模型卸载时释放程序并重置 ANE 计数。

## 内核与数值

C++ 直接加载 MLX 和 Metal。PLE 从映射文件按行访问，预填充时由 CPU 异步取行，与首层计算重叠。直接映射缓存最多 131072 行。GDN 使用 r8/h16，长文本使用 QSA 72 和排序路由 GEMM 31。D30 vec/prevec 将 3-bit 路由专家解包、Gate/Up、SwiGLU、共享专家及 Down 合并为两次 Metal 调度。D8 图回放按请求、层号和窗口宽度隔离，位置相关注意力和 PLE 数据保持动态。根据验证成本和接受率调度 0 至 3 个草稿，候选词表只用于草稿，目标模型保留完整词表验证。

metrics 包括模型内首 token 时间、Decode 速度、图捕获与回放次数、融合层数、缓存与预取计数、MLX 分配峰值、进程结束时的内存占用、进程 CPU 时间、macOS 进程归因能耗。计时从语言模型推理起算，不含连接、分词和视觉编码。进程归因能耗不代表整机电量。return_token_ids=true 可查看非流式输出的 token ID。浮点路径与旧累计版仍存在分叉，不保证逐 token 等价。

## 构建和边界

~~~sh
local/m1max/build
~~~

独立开发包已带 MLX 0.32.5 原生 SDK、json-c 和 PCRE2 的头文件与静态库、两份专用 Metal 库以及构建所需的 oMLX C++ 源文件。需要 Apple Clang 和 macOS SDK。构建缓存、临时文件和程序放在包内 .dev/cpp。缺少原生依赖的仓库副本首次构建可传入 MLX SDK 根目录。首次缺少 json-c 或 PCRE2 时从 /opt/homebrew 复制已有文件。脚本不安装全局包。缺少专用预编译 Metal 库时仅用 MLX 标准算子替代 QSA 72 和 GEMM 31。

语音识别使用 whisper.cpp v1.9.6 静态库。包内已附库、头文件、MIT 许可和 77,691,713 字节的多语种 ggml-tiny.bin。原始仓库首次配置可将已有 whisper.cpp 源目录传给 local/m1max/build-speech，再运行 local/m1max/build。将 [Whisper Tiny 权重](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin) 放入 .dev/cpp/models，SHA-256 为 be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21。构建脚本不下载模型。

这是本机 Qwen4 的独立 C++20 服务，Apple 系统框架调用使用 Objective-C++。上游通用 Python 服务源码仍在仓库中，独立包内不包含 Python。尚未覆盖完整的官方后台、账号和子密钥管理、下载与转换、LoRA、其他模型架构、完整协议选项、专用音频模型、实时抢话、跨机发现和分片执行。请勿当作上游全部功能的等价替代。
