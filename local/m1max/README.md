# M1 Max 本地 C++ 推理服务

适用于本机 Mac Studio 的 Apple M1 Max、10 核 CPU、24 核 GPU 和 64 GiB 统一内存。只支持已校验的 Qwen4-35B-A3B-oQ3e-mtp 文本权重。每次处理一个请求。进程只监听本机，关闭终端服务可按 Ctrl-C。

## 启动与验证

在项目根目录运行以下命令。独立运行包解压后也可以在解压目录执行。

~~~sh
local/m1max/serve
~~~

默认地址为 http://127.0.0.1:18092/v1 。另开终端可以运行接口测试。

~~~sh
local/m1max/check-native
curl -sS http://127.0.0.1:18092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-oQ3e-mtp","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":64,"temperature":0}'
~~~

启动器直接执行 .dev/cpp/server。默认模型路径为 /Volumes/T1000/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp 。可以用 --model DIR 指定同一份模型的其他位置。程序直接读取 JSON、tiktoken.model 和七个 safetensors 分片，不执行模型附带的代码。--port 可指定本机端口。--chunk 指定预填充分块，默认 1024。--depth 指定 MTP 深度上限，默认 3，设为 0 使用单步解码。旧参数 --native-loop 仍可传入，所有请求都走 C++。

## 接口与限制

支持 GET /health、GET /v1/models、POST /v1/chat/completions 和 POST /v1/completions。支持纯文本、原始 token ID 输入、SSE、停止字符串、temperature、top_p、top_k、seed 和 max_tokens。聊天默认关闭思考，chat_template_kwargs.enable_thinking 可开启。非流式请求加 return_token_ids 可以检查未含终止符的生成 ID。stream_options.include_usage 可要求在流结束前发送用量。输入加请求的输出上限最多 16384 token。此上限是本地服务设置，当前长文本回归覆盖 3057 token。

服务无鉴权，拒绝携带 Origin 的跨域浏览器请求。仅用于可信本地客户端。未迁移官方管理界面、多模型路由、图像和音频、工具调用、嵌入、重排、联网功能或跨请求前缀缓存。只使用 CPU 与 GPU。原项目通用服务、历史实验和基准工具仍在仓库，独立服务不会调用它们。旧版启动器及复现实验说明可从 edb450e9 查看。

## 原生实现

C++20 负责 HTTP、BPE、聊天模板、模型加载、40 层前向、采样与生成。MLX C++ 和 Metal 执行计算。PLE 通过只读映射按行访问，保留量化权重和 FP16 激活。每个请求独立持有 GDN 状态、卷积窗口、KV 和 QSA 索引。M1 Max 构建包含 QSA 72、排序路由的预填充 GEMM 31，以及 GDN r8/h16。路由投影合并 Gate 和 Up，短序列用 MLX gather_qmm。此前的 D30 自定义验证内核和 Python 扩展中的计算图回放没有直接复用。

贪心生成可使用 MTP。草稿端根据接受率在完整词表和含近期 token 的候选词表间切换。目标端始终以完整词表验证。拒绝草稿时按接受长度回滚 GDN、PLE、卷积、KV 和索引。原生调度器按最近各深度耗时与条件接受率选择 0 到 3 个草稿。非零温度走 C++ 单步采样。不同批宽的计算和原累计版可能产生不同的 token 序列。尚未证明数值等价。

metrics 的 ttft_s 从进入模型推理算到第一个 token，decode_tps 以其余 token 数除以后续耗时。流式写出等待也会影响计时。mlx_peak_bytes 是请求期间的 MLX 分配峰值，footprint_end_bytes 是请求结束时的进程内存占用，cpu_ns 是进程 CPU 时间。process_energy_nj 是 macOS 进程能耗计数器增量，无法表示 GPU 或整机总能耗。

## 项目内构建

已有本地 SDK 时在仓库根执行 local/m1max/build。首次构建可传入 MLX 0.32.5 原生 SDK 根目录，需有 include/mlx、include/metal_cpp 和 lib 下的 libmlx.dylib、libjaccl.dylib、mlx.metallib。本机使用已存在的原生文件，复制到 .dev/cpp 后独立链接。静态 json-c 和 PCRE2 及其头文件也缓存于 .dev/cpp。首次缺少它们时读取 /opt/homebrew 中已有文件。脚本不安装依赖，不写全局配置。构建需 Apple Clang 和 macOS SDK。

本机已有 .dev/lib/d28 和 .dev/lib/d31 中的原生 Metal 库时，脚本会针对当前仓库的 C++ 源文件应用两个小补丁到构建目录，链接专用实现。缺少任一专用库时使用 MLX 的注意力和量化矩阵算子。独立运行包已经包含两个专用库和 MLX 运行库，不含模型、解释器或开发头文件。源码补丁以 edb450e9 为基准。
