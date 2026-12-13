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

按 Ctrl-C 结束前台进程。服务只绑定 IPv4 回环地址，不配置系统常驻任务。服务未配置身份认证，只适用于可信单用户本机，不要把端口代理到共享网络。控制台允许同源请求。

## 模型与参数

| 参数 | 行为 |
|---|---|
| --model DIR | 指向同一架构、量化布局和文件命名的权重，目录名作为默认模型 ID |
| --register ID=DIR | 可重复指定。按请求中的 model 切换，先卸载再加载，注册路径只能由启动者提供 |
| --port N | 默认 18092 |
| --chunk N | 预填充分块 32 到 1024，默认 1024 |
| --depth N | MTP 深度上限 0 到 3，默认 3。设为 0 使用单步解码 |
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

图片通过 chat 的 image_url 或 Responses 的 input_image 传入 base64 data URL，Messages 支持 base64 image。每条请求最多 4 张，HTTP 请求体上限 12 MiB。图像使用 ImageIO 解码为 sRGB，并经过 27 层视觉编码、空间合并及多维旋转位置编码。不读取任意本机文件，也不自动下载远程 URL。没有接入视频或音频推理。

单次请求最多 16384 个输入与输出 token，单次输出最多 8192。cache_prompt=false 绕过前缀缓存。只保留最近一次文本预填充的完整状态，按相同前缀和生成模式恢复，图片不参与前缀复用。Responses 默认存于进程内，最多 32 条且合计不超过 32 MiB，store=false 关闭当次保存。退出进程后清除。

## 内核与数值

C++ 直接加载 MLX 和 Metal。PLE 从映射文件按行访问，预填充时由 CPU 异步取行，与首层计算重叠。直接映射缓存最多 131072 行。GDN 使用 r8/h16，长文本使用 QSA 72 和排序路由 GEMM 31。D30 vec/prevec 将 3-bit 路由专家解包、Gate/Up、SwiGLU、共享专家及 Down 合并为两次 Metal 调度。D8 图回放按请求、层号和窗口宽度隔离，位置相关注意力和 PLE 数据保持动态。根据验证成本和接受率调度 0 至 3 个草稿，候选词表只用于草稿，目标模型保留完整词表验证。

metrics 包括模型内首 token 时间、Decode 速度、图捕获与回放次数、融合层数、缓存与预取计数、MLX 分配峰值、进程结束时的内存占用、进程 CPU 时间、macOS 进程归因能耗。计时从语言模型推理起算，不含连接、分词和视觉编码。进程归因能耗不代表整机电量。return_token_ids=true 可查看非流式输出的 token ID。浮点路径与旧累计版仍存在分叉，不保证逐 token 等价。

## 构建和边界

~~~sh
local/m1max/build
~~~

独立开发包已带 MLX 0.32.5 原生 SDK、json-c 和 PCRE2 的头文件与静态库、两份专用 Metal 库以及构建所需的 oMLX C++ 源文件。需要 Apple Clang 和 macOS SDK。构建缓存、临时文件和程序放在包内 .dev/cpp。缺少原生依赖的仓库副本首次构建可传入 MLX SDK 根目录。首次缺少 json-c 或 PCRE2 时从 /opt/homebrew 复制已有文件。脚本不安装全局包。缺少专用预编译 Metal 库时仅用 MLX 标准算子替代 QSA 72 和 GEMM 31。

此包针对本机 Qwen4 服务。管理页是独立的本地控制台。官方完整后台、账号、模型下载、全量推理参数与错误协议、专用嵌入及重排模型、音频、视频、MCP、联网搜索、集群以及其他模型架构未完整移植。执行使用 CPU 和 GPU，没有启用 ANE。仓库原有通用服务和历史 A/B 工具仍保留，运行本服务无需启动它们。
