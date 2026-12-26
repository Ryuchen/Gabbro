# Gabbro 本机验证

在仓库根目录按改动范围选命令。首次运行 WebUI 构建可能需要联网下载锁定的 npm 依赖。缓存写入项目的 `.dev/cpp/web-tools/`。

| 命令 | 前置条件 | 检查内容 |
| --- | --- | --- |
| `make check-fast` | Node.js、npm 和 shell | 构建和启动脚本语法、JavaScript 语法、每种语言的登录页、管理页和聊天页。页面只在内存中渲染，不替换本机 WebUI |
| `make check MODEL=目录` | [本机构建环境](../README.md#quick-start)和 Qwen4 | 服务构建、CLI、临时服务、管理接口、真实推理、前缀缓存和重启 |
| `make check-kernels MODEL=目录` | 本机构建环境、MLX 0.32.5 SDK 和 Qwen4 | 硬件匹配、取消后恢复缓存上限、HC 单行与多行输出、GDN 预填充交接、部分接受及回滚后的下一步输出、同分专家路由、量化矩阵计算和目标 logits |
| `make check-all MODEL=目录` | 以上全部 | 先检查Qwen4 模型目录，串行执行上述三项，共用一次服务构建 |

## Rattle 生成代码

[engine/layers](../engine/layers) 包含 Qwen4 MoE 与运行时的 233 个执行计划，[engine/kernels](../engine/kernels) 包含模型算子。Rattle-Metal 提供编译后端、5 个共享状态计划和通用算子。`make build` 用 Python 3 核对 `engine/artifacts.json`，将随仓库分发的 `src/gabbro/cpp/rattle/plans.s` 汇编为 Darwin ARM64 目标文件，链接进服务。构建未改动的源码无需相邻仓库和 Linux 环境。

修改 `.rt` 后，使用同级 Rattle-Metal（或指定 `RATTLE_METAL`）和已构建的 Linux Stage 5 编译器。以下示例使用正在运行的容器，`RATTLE_ROOT` 指向容器内含 `build/rattle` 的目录。也可以[在 Linux 导出](https://github.com/Ryuchen/Rattle-Metal#generate-the-qwen4-layer-plans)并指定 `MIR_DIR`，默认目录为 `.dev/engine/mir`。

```sh
RATTLE_CONTAINER=rattle-builder RATTLE_ROOT=/work/rattle make engine
make verify-engine
make check-all MODEL=/path/to/model
```

`make engine` 重新生成并更新清单。`make build` 在输入改变时自动执行同一生成流程。`make verify-engine` 在临时目录重新生成并逐字节核对，不更新仓库。导出的源码必须与当前源码相同。升级后端时，先审核 Rattle-Metal 的生成器和共享源码，再执行 `python3 -B engine/build.py pin` 更新 `engine/toolchain.sha256`，重新生成并提交源码、产物和清单。

`plans.s` 实现控制流。纯标量函数按 C 调用约定直接传递 32 位或 64 位无符号整数，其余计划通过 `rattle/*.inc` 绑定宿主回调。`engine/handles.json` 依次声明返回值和参数的句柄类型，`-` 和省略的尾部参数表示标量。张量保留在单次调用的局部槽位中。回调通过独立的两个寄存器返回标量位模式和异常标记，双精度和 64 位无符号整数都能完整返回。回调抛出异常时计划立即返回宿主，由宿主重新抛出异常。

正式编译器的 MIR 还生成 `rattle/decode.h`、供离线编译的 `rattle/ane_hybrid.metal` 和十个 Metal 内核头文件。`top_mask.h`、`top_token.h`、`cache_rows.h`、`kv_pack.h` 和 `select_eight.h` 单独使用 Rattle-Metal 的 `make headers` 更新，从 `.build/` 复制到 `src/gabbro/cpp/` 后运行 `make verify-header`。在 Rattle-Metal 运行 `make verify-layers MIR_DIR=/path/to/qwen4-mir` 检查 ARM64 调用和 GPU 结果。

### 生成与前缀缓存

`generation_setup.rt` 决定草稿深度、成本策略和前缀复用条件。压缩 KV、外部草稿和多模态请求不读写文本快照。`prefix_insert.rt` 和 `prefix_walk.rt` 管理前缀树的拆分与查找。`prefix_candidates.rt` 先尝试完整长度，再按二的幂递减到 1,024，只恢复长于内存命中的快照。`prefix_store.rt` 根据字节预算和块数上限决定写盘、保留和淘汰顺序。

`ple_lookup.rt` 计算每个词元的 16 个嵌入行索引，并更新前两个词元的历史。`prompt_key.rt` 计算提示词匹配用的索引键。两者使用 64 位无符号回绕运算，宿主保留实际表数据和内存复制。

`generation_loop.rt` 控制剩余词元数和取消检查。`prefill.rt` 负责从命中位置分块、保存检查点和调用 `prompt_token.rt` 发出首词元。部分命中时从缓存末端继续，最后一个提示词元单独投影。完整命中时直接使用缓存中的隐藏状态。首词元回调要求停止时，立即结束生成。

`proposal_window.rt` 在验证深度限制内调度提示词查找、MTP 和外部草稿。成本策略暂缓草稿时保留待处理的隐藏状态，恢复后先合并，再检查草稿偏移。`draft_chain.rt` 在提示词查找命中时异步提交草稿状态，预测到结束标记时停止追加。`draft_vocab.rt` 根据拒绝位置的目标词元选择下一轮草稿词表。没有适配器时，如果该词元落在常规候选范围内，拒绝本身不触发全词表投影。最终验证始终使用全词表。ARM64 回调测试检查执行顺序，`make check-all` 用真实模型对照串行采样及前缀恢复结果。

采样计划决定强制结束思考、约束采样、贪心和随机采样的顺序。`sample_adjust.rt` 先应用偏置，再计算重复、存在和频率惩罚。`sample_mass.rt` 用双精度计算概率、截断和累积质量，`sample_token.rt` 用一次均匀抽样确定词元。`sample_rank.rt` 和 `heap_adjust.rt` 排列候选词元。`random_seed.rt` 和 `random_word.rt` 初始化并推进 MT19937，每次随机采样取两个 32 位随机数。宿主提供状态存储和数学库函数。固定种子用例检查连续 14 个词元和下一次随机数。生成窗口遇到首个不匹配时保留该行的目标词元，后续草稿行不触发回调，也不影响思考预算和惩罚计数。

`decode_round.rt` 在交付词元前结算已接受的草稿。回调停止后不得继续交付。`graph_resolve.rt` 区分动态输入、常量与待调度节点。`graph_lower.rt` 先检查整张图，再合并可融合的节点。`graph_results.rt` 恢复重复输出、输入别名和常量。`cache_extend.rt` 决定缓存扩展和前缀切片。检查 `model_pass.rt` 的直接执行、录制和回放三条路径，确保偏移只推进一次。`graph_slots.rt` 和 `graph_unpack.rt` 分别决定输入顺序和输出区间。`graph_fence.rt` 在读写依赖和工作区复用时保留屏障。`attention_dispatch.rt` 和 `router_layout.rt` 的 ARM64 用例覆盖临时区大小、调度顺序和分区阈值。

`draft_shortlist.rt` 只从最近的词元中收集词表外候选，补齐前记录有效长度。`draft_observe.rt` 更新各深度的实际耗时和条件接受率，`draft_extend.rt` 同时考虑下一步和整个窗口的开销。`completion_depth.rt` 预热后先测串行成本，再测可用深度。`adaptive_depth.rt` 按条件接受率及每轮时间选择深度。`prompt_match.rt` 逐个核实候选词元，成本策略暂停神经网络草稿时仍可命中提示词。非贪心生成只投影分数，采样测试同时核对分数和随机数序列。

### Metal 调度与层状态

`scratch_layout.rt` 为单个算子和融合图计算 256 字节对齐的临时缓冲区偏移。`activation_pool.rt` 决定哪些矩阵可以尝试复用。`encode_plan.rt` 先分配输出，再按计划编码各步，并根据临时区依赖插入屏障。`layer_state.rt` 让 GDN 录制和回放共用检查点布局。

解码用例将一至四行的 GDN 打包投影分别与四个独立投影对照。多行验证只写最终 FP32 状态，另存键、衰减和更新因子。部分接受时，`recover_state.rt` 从原始状态顺序重放已接受的更新。检查每一个前缀和恢复后的下一步输出。文本 Attention 在归一化后保留 FP16 舍入点，再计算旋转位置编码。

分组专家直接从路由直方图生成分块。将融合 Gate、Up 和 SwiGLU 的输出与独立量化乘法及激活对照。短输入使用 FP32 点积，分组矩阵路径按 FP16 权重规则计算。

`graph_schedule.rt` 记录每个槽的最后读取，并保留所有返回值。图回放只在最后一次读取已越过 Metal 屏障后复用临时空间。分支图用例检查四个中间结果最多占用三个临时块，连续两次回放的输出分别为 14 和 21。

| 分块内核 | 实际调用 | 对照内容 |
| --- | --- | --- |
| `quant_tile.h` | 64×64 量化预填充投影，32×8 和 32×32 窄投影，32×32 分组专家和 FP16 矩阵乘法 | MLX 量化矩阵乘法、分块求和、权重分组、非整块行列和专家路由 |
| `prompt_matrix.h` | 满足尺寸条件的 3 至 16 行宽矩阵投影 | 跨字节解包、四组 FP32 累加和末行裁剪 |
| `prompt_delta.h` | 长提示词 GDN | 与 MLX 对照 1 至 2048 词元中 11 种长度的输出和最终状态，包括八行分块边界 |
| `sparse_tiles.h` | 按索引访问 512 个块的稀疏 Attention | QSA-72 参考实现、末块因果边界、非连续 V 和 INT8 KV |

`engine/kernels/tiles/helpers` 下的 8 个 Rattle 函数负责投影的专家偏移、尾块读取、权重解包、分块清零、加载、累加、门控和写回。另外 4 个负责 GDN 行寻址、分块缩放、减法和状态更新。修改后重新导出 MIR，更新对应的 `quant_tile.h` 或 `prompt_delta.h`。

生成器会将可识别的循环条件和步长放到 Metal 循环头，展开小型固定分块。量化投影的每个分区必须包含完整的权重组（32、64 或 128 个元素），FP16 投影保留尾块检查。分块预取输入和权重，越过行尾的 SIMD 组仍参与屏障，跳过无效的矩阵乘加。6 位解码投影每四个权重读取三个字节，8 位投影直接读取字节，均按原顺序累加。HC 下投影在最后一次归约后执行激活。GDN 在卷积准备时生成门控值。MoE 在专家归约后直接合并共享专家。GDN 的完整八行与尾块由同一段 MIR 生成，Rattle-Metal 的 `make verify-layers` 对照 7、8、9、23 行的输出和最终状态。

`engine/kernels/decode` 的 80 个函数体覆盖张量视图复制、ANE 转置与缩放、嵌入、标签概率、PLE、HC、量化和稠密投影、LoRA、GDN、QSA、Attention 与 MoE。`engine/dispatch.rt` 定义 81 个调度入口的线程网格、缓冲区绑定和条件选择。`engine/dispatch.json` 记录宿主与 Metal 的接口。`engine/constants.rt` 提供模型参数、文件名和分词规则。Metal 模板用 `@model(name)` 引入模型数值，用 `@const(name)` 引入对应分块算子在 Rattle 中声明的 `u32` 常量。各目录的 `bindings.json` 将外部操作映射到 Metal 指令。`engine/metal/*.metal.in` 提供 Metal 地址空间、类型和编译时参数，`@body` 引入 Rattle 计算逻辑。修改模板后使用已有 MIR 重新生成产物。用 `make check-kernels MODEL=/path/to/model` 检查真实权重与调度。分区 Attention 对照包含 65,537 个词元的边界，重复专家用例让 2 至 4 个词元以不同顺序选中同一组专家，与独立的逐词元投影对照。

窄投影在 8、9、32 和 33 列切换分块，检查同一量化格式交替使用不同网格时的结果。分组专家只输出词元位置、逆排列、块表及计数。检查逆排列能否还原每条路由的词元位置。

`gemm_layout.rt` 决定量化预填充、FP16 和分组专家的分块大小、网格和线程数。`mix_layout.rt` 决定 HC 混合层的分组。生成的归一化与下投影共用线程组内存，上投影函数体负责激活、门控、注入和合并。下投影的每个 SIMD 组复用归一化输入，单词元算 2 行，验证窗口算 4 行，上投影的每个线程组复用激活计算 128 个输出。层内和词表头的调度都要对照检查，覆盖带注入和不带注入的情况。

`draft.rt` 决定 MTP 草稿层的输入投影、Attention、专家和残差路径。覆盖提示词末尾、单词元、延迟补算、多模态、适配器和共享专家分支。草稿 Attention 直接接收草稿位置，目标模型的位置在执行期间保持不变。默认采样模式下，`draft_chain.rt` 先在 GPU 上串联候选，再一次性读回，遇到停止词时截断。短名单在选出局部下标后映射回真实词元。

`graph_visit.rt` 按依赖顺序遍历共享节点，检查同一常量被多个输出引用时只绑定一次。图合并按唯一输出分配槽位，检查重复结果、直接导出的输入、空图和未合并的视图回放。`graph_allocate.rt` 按最后读取位置和已完成节点分配临时缓冲区。`graph_consume.rt` 逆序处理同一节点的重复输入，只有最后一次读取能移走张量。

`graph_action.rt` 决定整模型直接执行、建图或回放。同一窗口复用图时，KV 容量、Attention 分区数和稀疏模式必须匹配。`partitions.rt` 和 `verification_depth.rt` 共用分区规则，验证窗口不得跨越分区边界。Rattle-Metal 的 ARM64 回调测试检查 1,024、8,192、32,768、65,536 附近的分区选择和 2,051 至 2,052 的稀疏切换。Gabbro 的内核测试遍历各窗口宽度和分区边界。

服务、内核测试和分析工具链接同一套 ARM64 计划，按权重布局执行全部 40 层（30 层 GDN、10 层 Attention），管理张量、缓冲区和 Metal 调度。生成的计划也决定 PLE 注入位置、DFlash 采集位置和部分接受后的状态恢复顺序。

运行 `make check-all MODEL=/path/to/model` 对照原生运行时和 MLX。逐层检查覆盖 128 个词元的预填充、3 次单词元解码以及宽度为 2、3、4 的验证各两次，共建图 160 次、回放 200 次。预填充时单独计算 HC、主分支、残差和 MoE，重建每层输出并逐字节比较。指纹覆盖 PLE 窗口、GDN 卷积和递归状态、有效 KV 行及 QSA 索引。

## QSA 融合掩码

`Session::selection` 需要稠密掩码时，`native::sparse_mask` 在一次 Metal 调度中完成 Top-512 和因果掩码。分区索引与有序块列表保留独立路径。`make check-kernels` 把融合输出与 MLX 参考及原来的分步选择比较，覆盖同分、跨 2048 边界和长上下文。

在 Gabbro 构建后，可回到 Rattle-Metal 运行 `make benchmark` 对照 GPU 耗时，运行 `make model MODEL=/path/to/model` 对照原版与融合版的实际调度、隐藏状态和后续 logits。

## 准备权重

- 将 `MODEL` 指向 Qwen4-35B-A3B-oQ4e-mtp 的实际目录。该目录应直接包含 `config.json` 和权重分片。
- 预检查只确认配置和至少一个权重文件存在且非空。缺失分片、格式错误或模型不兼容仍需实际加载才能发现。

首次构建需指定 metal-cpp 头文件目录。只有独立的内核对照程序链接 MLX 0.32.5，SDK 应包含 `include/mlx` 和 `lib`。已有项目内缓存时可省略对应路径。服务和 `make check` 无需 MLX。

内核测试分别运行原生程序和对照程序，比较预填充、解码、logits、各层 GDN 状态及八种视觉输入的 SHA-256，并逐个比较两种 MTP 深度下的 token。支持 ANE 共享事件时还会检查跨槽位的共享专家输出。

```sh
make check-all METAL_CPP=/path/to/metal-cpp MLX_SDK=/path/to/mlx-sdk MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp
```

## 如何解读结果

快速检查不会执行浏览器交互或加载原生程序。服务测试使用独立配置和临时端口，客户端启动器使用替身。内核测试发生非零差异时先查首个失败的层和窗口宽度。上述命令不包含历史的 632 个 token 回放，也不采集稳定性能基线。

做性能比较时固定 Git 提交、模型版本、提示词 token、分块、采样、草稿策略和缓存条件。先比较输出 ID，再分别记录冷启动、预热和前缀命中的首 token 延迟、生成速度、内存、磁盘和能耗。保留各轮结果，记录同时运行的其他模型及交换活动。

## JSON 释放与模型切换

`make check-kernels` 在初始化 GPU 前重复解析和释放嵌套 JSON，检查堆分配数量是否持续增加。此项覆盖 [json-c #936](https://github.com/json-c/json-c/pull/936) 修复的发布构建问题。项目使用固定提交与 SHA-256 校验值，缓存位于 `.dev/cpp/deps/`，静态库和头文件位于 `.dev/cpp/json-c/`。离线构建时可预先将对应的 `json-c-<完整提交哈希>.tar.gz` 放入缓存。

## 稳定性回归

`make check MODEL=目录` 会在临时服务里建立一个空闲连接，同时发出健康检查，验证服务还能接收请求并回收连接。它也覆盖以下失败路径。

- 新目录内的模型名与已有别名冲突时，磁盘配置、内存设置和原模型列表都应保持不变。
- 桌面集成写入后，如果主配置替换失败，应恢复原始文件内容并移除新建的活动配置。故障注入只针对测试进程的临时主目录。多文件回滚依赖进程仍在运行，不能保证断电时所有文件同时恢复。
- 音频处理成功或解码失败后，临时音频都应释放。

### 单进程持续测试

单独执行以下检查，常规回归不会自动运行长测。

1. 记录提交、编译选项、模型版本、端口和后台负载。用独立的运行目录与回环端口启动测试副本，不复用常用配置或数据库。确定本轮使用的入口，`./gabbro serve` 的健康状态为 `healthy`，原生 `--model` 入口为 `ok`。
2. 保持同一服务进程至少 30 分钟。固定输入 token，轮换 512、1024、2048 和 4096 长度，温度为 0、草稿深度为 3、关闭自适应。关闭前缀复用时核对 `cached_tokens` 为零，逐条比对参考 token ID。
3. 每轮重复发送一组可缓存请求，检查第二次命中与输出一致性。交替完成流式请求和主动断开流式响应，随后检查健康状态及下一轮推理。将主动断开与非预期失败分开计数。
4. 按轮采集同一进程的文件描述符、RSS 和系统换入换出页数。按请求记录 `footprint_end_bytes`、`mlx_peak_bytes`、首 token 延迟和生成速度。比较预热后前后两段相同输入的结果，避免把首次加载和缓存驻留计为泄漏。
5. 服务退出、超时或输出不一致时保留首个异常的输入和轮次。结束后只停止测试副本，确认端口已释放。长测期间发生构建或其他模型活动时，不把结果当作独占硬件的性能基准。

## Qwen4 Lightning MTP verification on M1 Max

The [archived oQ4e comparison with oMLX 0.8.7](https://github.com/Ryuchen/Gabbro/blob/abedcd82/README.md#gabbro-vs-omlx-087) used the pre-1.0 code corpus.

This earlier comparison used oMLX 0.8.6rc2 and Gabbro v0.9.0,
one greedy request, embedded drafts, fixed depth two, FP16 activations,
mapped PLE, no prefix reuse and no ANE. Depth two normally gives three
target rows including the current token. The last window can be shorter.

| Stage | oMLX 0.8.6rc2 | Gabbro v0.9.0 |
| --- | --- | --- |
| Setup | `utils/model_loading.py` selects native MTP and fixed depth. Qwen4 skips exact hybrid projection pairs under MTP. | `decode.h` primes the draft cache with shifted prompt tokens. |
| Proposal | `patches/mlx_lm_mtp/batch_generator.py` chains the embedded head and can copy context. | `PromptLookup` can replace `DraftHead` proposals. Check `lookup_drafted` before attributing gains to the head. |
| Verification | `_call_backbone_captured` arms row-exact projections for the single-request Qwen4 marker. Eligible `row_exact_qmv` tiles share weights across rows and preserve each lane's reduction order. | `Session::forward` verifies the window. `affine_rows.h` dispatches separate grid rows per token, including the 6-bit target vocabulary projection in `metal_head.h`. |
| Commit | Qwen4 starts a speculative cache transaction. The batch generator commits the matching prefix and handles rejected state. | `Session::settle` retains the accepted prefix of recurrent, PLE and attention state. |

The official log reports initialization and draft attempts differently.
Compare equal output lengths and wall time. Check token IDs within each
engine before comparing costs. Operator isolation measures one projection
at a time. Fused GDN prework, MoE routing, cache activity and overlap can
change whole-request traffic. Never attribute all DRAM bytes to the LM head
or count bound buffer sizes as hardware reads.

## Qwen4 采样与草稿回归

采样计划在截断后的累积概率中选取词元。检查成本调度在有收益时继续生成候选，在收益不足时提前结束。草稿置信度应排除对齐填充项，目标采样器只确认匹配前缀和首个不匹配的词元。固定种子对照 libc++ 的离散分布，逐次检查词元和随机数状态，包括只剩一个候选的情况。MTP 的 HC 下投影与注入在量化格式相同时共用一次调度，验证激活和注入值，同时对照专家残差与完整输出序列。

在 Qwen4 上运行 `make check-all` 时，以下检查自动执行。它们验证给定范围内的行为，不构成对所有输入的数学证明。

| 入口 | 验证内容 | 通过条件 |
| --- | --- | --- |
| `check-kernels.cpp` | Attention 验证窗口 | 在上下文上限内遍历所有合法起点和深度 0～3。每行与串行计算使用相同的分区数，窗口取允许的最大长度 |
| `check-kernels.cpp` | MTP 回滚 | 2～4 行窗口部分接受后，改走与拒绝位置不同的分支。历史位置、PLE 和串行一致，连续三步 logits 及后续 GDN 状态逐元素相等 |
| `check-kernels.cpp` | 前缀树 | 从两种 token 组成的 1～3 位序列中依次插入三个不同快照，遍历插入顺序。长度 0～5 的查询与线性扫描命中同一快照 |
| `check-cli.cjs` | 合批预填充 | 用 1093、1042 和 67 个 token 的请求混合启用与关闭 MTP。检查流式请求执行期间排队的三条一起合批，队列清空后新一轮首条独立、其余两条合批，并核对合批行数、缓存统计和串行输出 ID |
| `check-cli.cjs` | 部分前缀恢复 | 两条分支按 A、B、A 顺序只读复用 1024 个 token，重启后从 SSD 恢复 B。每次命中长度准确，输出 ID 与各自禁用缓存时一致 |
| `check-cli.cjs` | 草稿策略 | 固定种子，以深度 0 为参考，比较自适应、成本调度和提示词续写候选被接受或拒绝时的完整输出 ID，并检查相应路径确实执行 |

补充手动检查时可以扩展以下输入和策略。

1. 用相同输入、分块、温度和固定种子发送非流式请求，打开 `return_token_ids`，关闭前缀缓存。以 `mtp_depth=0` 为参考。在 `mtp_sampling="target"` 下，分别检查固定深度 1 至 7 和成本调度，逐项比较完整 ID 序列。先确认 `metrics.drafted` 大于零，避免把全部串行执行误判为验证成功。
2. 在代码和自然语言输入上分别运行，记录 `depth_counts`、草稿接受数、首 token 延迟和 Decode 速度。成本策略需要在请求内测量各种深度。相同输入长度下，接受率差异可以改变调度结果。
3. 安装[指定的外部草稿权重](../src/gabbro/README.md#qwen4-生成策略)后，`make check` 自动执行 DFlash2 采样对照。独立复测时确认 `dflash_active` 为真且缓存命中数为零。草稿候选可以不同，目标模型在相同采样条件下应输出相同 token。
4. 单测 Burst Decode 时固定深度，检查流式事件顺序和取消请求。单测保温时固定空闲时长，分别记录空闲能耗与下一条请求的首 token 延迟。保温窗口设得比卸载期限更长，验证模型仍按时卸载。
5. 开启 `mtp_sampling="rejection"`，固定深度、非零温度和种子，重复请求并核对 ID。草稿采样也消耗随机数，跨模式比较应检查概率分布。`check-kernels.cpp` 用已知分布检查接受和残差抽样，覆盖目标分布截断后候选概率为零的情形。

### 配置对照与质量代价

`src/gabbro/check-quality.cjs` 连接运行中的服务，在两种请求配置下发送相同固定语料切片，比较完整 token ID 序列和逐位置 logprob 分布。它报告首个分歧位置、前缀一致率、两配置共享 top-k 支撑上重归一化的 KL、选中 token 的 logprob 漂移和各自墙钟时间；输出不一致时退出码非零，`--allow-diff` 降级为仅记录。提示词默认取 `data/bench_corpora/novel_en.txt` 前 2,875 字节和 `code_python.txt` 前 3,730 字节，从 1.0 开始代码语料换为 CPython 3.13.11，相同字节长度对应的 token 可能不同；`--prompts` 接受自定义 `文件:偏移:长度`。这把上文第 1 条手动检查从「ID 是否一致」扩展到「分布偏移多少」。

```sh
node src/gabbro/check-quality.cjs --port 18092 \
  --a '{"mtp_depth":0,"adaptive_mtp":false}' --b '{"mtp_depth":3,"adaptive_mtp":false}'
```

读结果时有三个限制。第一，分布比较止于首个分歧位置，之后文本无关，不计入统计。第二，墙钟时间包含服务空闲后的模型重载和 logprobs 上报路径本身，仅作参考；速度对照应另行使用不带 logprobs 的既有性能工具测量。第三，KL 在 `top_logprobs`（默认 5）处截断，只度量两配置头部候选共享支撑内的分布差异，不是全词表 KL。

### 单会话 KV 审计

`src/gabbro/profile-decode "$MODEL" --kv 4096 8192` 使用固定合成输入，首个输出计入 Prefill，后续 8191 次贪心生成计入 Decode。为固定工作量，遇到结束符仍继续生成，不能用于评判回答质量。阶段行依次给出 token 数、起止单调时钟纳秒、系统和 GPU DRAM 字节、进程归因能量 nJ、CPU 毫秒和读盘字节。

`cache` 行按主模型 KV、QSA 和 GDN 统计张量字节、去重 Metal 分配字节、mincore 报告的驻留页与缓冲区交集。驻留页是采样时的映射状态，不等于进程独占物理页。按首次出现的类别归属共享分配。`process` 行给出物理占用、活跃池、空闲池和活跃池峰值，单位均为字节。审计在计时区间之外执行，不含前缀快照和草稿模型。

### SoloSpec 理想草稿上限

真实输入使用相同的 FP16 KV 路径。将仓库源码或文档用模型分词器编码为一行空格分隔的 ID，保存到 `prompt.ids`。下例首轮自由生成，第二轮每步喂入参考序列的前一个 ID。两轮都执行完整词表预测。要求 `matches 8192`，并比较完整 ID 行。保存输入和输出文件的校验和，以便跨版本复测。

```sh
src/gabbro/profile-decode "$MODEL" --prompt 253952 8192 < prompt.ids > free.txt
{ cat prompt.ids; echo; sed -n 's/^ids //p' free.txt; } > replay.ids
.dev/cpp/profile-decode "$MODEL" --replay 253952 8192 < replay.ids > replay.txt
grep -qx 'matches 8192' replay.txt
```

在同一份回放上单独运行 `src/gabbro/profile-decode --trace "$MODEL" --replay 253952 8192 < replay.ids > trace.txt 2> events.txt`。负编号为 Prefill 块，正编号为 Decode 步。标准错误中 `wall` 给出编号、墙钟纳秒及采样标记，`cb` 给出编号和命令缓冲区 GPU 起止秒，`op` 给出编号、Metal 起止纳秒和内核名。仅对未采样步骤计算命令缓冲区时间并集与墙钟的比例。未覆盖时间包含 CPU 准备、同步和排队，不能推断整个 GPU 空闲。采样会拆分编码器，算子耗时只用于定位。插桩文件单独构建为 `.dev/cpp/profile-decode-trace`。

`src/gabbro/profile-decode "$MODEL" --projections` 逐组隔离投影。每行依次为标记、投影、行数、层数、重复次数、起止纳秒、读盘字节、系统读写和 GPU 读写字节。将 GPU 读写之和除以重复次数得到每次跨层扫描的流量。计数器覆盖设备，不能将重叠运行的访存精确归因于单个内核。

先运行 `src/gabbro/profile-decode "$MODEL" --kv 4096 8192 > .dev/cpp/serial.txt`，再用 `sed -n 's/^ids //p' .dev/cpp/serial.txt | .dev/cpp/profile-decode "$MODEL" --oracle 4096 8192 3`。深度 1、2、3 分别对应每轮最多验证 2、3、4 行。候选来自串行参考，目标模型独立执行每行并逐个比较 token ID，首次分叉即退出。这里假设提案零成本、全接受，只测当前验证器的上限。未运行 LoRA、双向草稿或 LiteTree，也不代表真实 SoloSpec 的速度。

用同一串行参考 ID 作为标准输入，`--kv8-replay 4096 8192` 每步将 FP16 上一步的 token 输入 INT8 推理，保留实际预测并报告与参考一致的数量。这项测量固定了输入序列，内部激活和专家路由仍可能不同。普通 `--kv8 4096 8192` 则使用 INT8 自己的预测继续生成。
