# Gabbro 本机内核

构建脚本 [build-quant](../src/gabbro/build-quant) 默认只编译 ANE 桥接内核。文本注意力内核在运行时编译。

- [sparse_gqa_attention.metal](../src/gabbro/metal/sparse_gqa_attention.metal) 仅供数值回归测试使用。`check-kernels` 通过 `build-quant reference` 单独编译它。
- [ane_hybrid.metal](../kernels/quant_matmul/csrc/ane/ane_hybrid.metal) 为本机 ANE 准备输入。[Objective-C++ 桥接](../kernels/quant_matmul/csrc/ane/ane_hybrid.mm) 负责提交和回收请求。

主模型的 3 位和草稿模型的 4 位专家投影在运行时编译。短输入使用 [expert_gather.h](../src/gabbro/cpp/expert_gather.h) 中的向量内核，128 行起使用 [prompt_gemm.h](../src/gabbro/cpp/prompt_gemm.h) 中的分块矩阵内核。

编译产物位于项目的 .dev/cpp 目录。运行方式见[本机验证](TESTING.md)。

[路由投影](../src/gabbro/cpp/verify.h)在 M1 Max 上按输入行数选择 FP32 累加顺序。单行和主模型逐 token 验证使用向量点积。普通多行输入在 2–32、33–96、97–160、161–2048、2049 行及以上分别使用 16、8、4、2、1 段。超过 32 行后，FP16 路由权重与量化投影共用分块内核，跳过解包。调整分段会改变舍入结果，运行 `make check-kernels MODEL=模型目录` 可对照 MLX 逐元素检查切换边界。

[文本注意力](../src/gabbro/cpp/model.h)按查询行数和有效键长度选择计算顺序。1–4 行使用[向量 GQA](../src/gabbro/cpp/metal_attention.h)。5–2047 行且没有 QSA 掩码时，通常使用[分块因果注意力](../src/gabbro/cpp/prompt_attention.h)。查询乘以 1/16 后按 FP16 舍入，分数和概率分别写回 FP16，Softmax 使用 FP32 归约。概率与 V 相乘时，先处理不足 16 项的尾块，再处理完整块。

5–8 行、无掩码且有效键长度至少为 128 时，[分段注意力](../src/gabbro/cpp/split_attention.h)分段读取 KV，再合并各段结果。首块恰好为 2048 行时使用完整因果分块内核。QSA 的布尔掩码由分块因果注意力处理。[索引注意力](../src/gabbro/cpp/indexed_attention.h)按选定的 KV 块读取数据，四个 SIMD 组共享分数。以上文本内核仍通过 MLX 管理数组和调度。

## 文本预填充的数据布局

GDN 的初始状态、卷积历史和 PLE 历史使用只读零缓冲区。各会话独立持有更新结果。文本 RoPE 频率表保留 M1 Max 上先计算正幂、再求倒数的 FP32 舍入结果，测试直接与 MLX 的 32 个值逐项比较。

量化投影读取按行连续的激活，分块时保留起始行的缓冲区偏移。首个注意力块直接读取按 token 排列的 V 投影。后续块通过 Metal 缓存写入内核更新 KV 和 QSA 索引，仍有快照引用时另分配输出。多块注意力的输出分别写入残差张量的对应行，省去中间拼接。HC 合并投影拆出的门控切片仍须按行整理。

`make check-kernels` 覆盖非零偏移投影、跨块残差、历史续算、缓存追加、回滚和快照。Metal 管线跟踪只统计 GPU 计算管线绑定，无法证明张量、内存分配或执行调度已经脱离 MLX。

## MTP 部分接受

验证窗口保留上次的三行卷积历史和本轮 QKV 投影。全部接受时直接使用 GDN 输出，不再拼接历史。回滚时，若保留一行或两行，`accepted_history` 从两份输入取出最后三行。若保留至少三行，直接引用本轮 QKV 的对应行。PLE 同样引用窗口中已接受位置的九行。主模型和草稿模型的稠密行视图保留原始缓冲区偏移。

## 权重和前缀缓存

[C++ Safetensors 读写器](../src/gabbro/cpp/safetensors.h)校验分片头、张量尺寸和数据区间。模型和适配器按张量读取。模型加载时原位转换 BF16 权重，PLE 大表继续按需访问映射区。磁盘前缀缓存按逻辑行顺序写出带偏移或非连续的视图，读取时先检查缓存标识和层数。

文件格式处理已独立于 MLX。读入的数据仍使用 MLX 数组，保存前仍通过 MLX 等待计算完成。内核测试用 MLX 交叉读写文件，并核对全部 65,536 种 BF16 位型的转换结果。

[加载器](../src/gabbro/cpp/weights.h)在校验量化形状后逐专家排列 Gate 和 Up 的权重、缩放和偏置。HC 的两个投影共享一块存储，独立视图供 LoRA 分支读取。归一化系数按 FP32 计算一次。

## 选词和草稿恢复

首 token、带适配器的验证和完整词表草稿共用 [Metal 选词内核](../src/gabbro/cpp/metal_head.h)。相同最高分取最小词表下标。需要概率、约束或惩罚时，C++ 从连续 FP16 输出读取分数。

自适应策略跳过草稿时保留已确认的隐藏状态。恢复草稿时，[分段归一化](../src/gabbro/cpp/draft_projection.h)把各段写到同一份结果的不同行，再统一投影。输入顺序和总行数必须与待补算的 token 一致。

## ANE 投影和共享专家

[投影准备](../src/gabbro/cpp/ane.h)直接解包 Q4 草稿投影和 Q8 共享专家。每个值用 FP32 乘加后舍入到 FP16。32 行和 128 行投影程序复用同一份 FP16 权重。共享专家按 2048 个通道归约每行的平方和，在 Metal 内选择二次幂缩放系数。

[ANE 桥接](../kernels/quant_matmul/csrc/ane/ane_hybrid.mm)按字节偏移读写连续缓冲区。投影每块 128 行，共享专家每块最多 512 行。每次复用四个 IOSurface 槽位前，先完成上一组输出读取。共享专家最后一块只写入有效行。短序列仍通过 IOSurface 锁定和转置传输。MLX 仍提供数组、分配器和命令编码器。

内核测试将解包结果与 MLX 逐字节比较。在支持 ANE 共享事件时，测试还会把 2049 行共享专家输出与五次独立投影逐项比较，覆盖非零输入偏移和槽位复用。

## LoRA 与读出

[适配器加载](../src/gabbro/cpp/weights.h)按 PEFT 或 MLX 文件布局读取两个矩阵。PEFT 矩阵转为输入通道在前的行主序。A 保留原始精度，B 按 FP32 乘以缩放系数。

[LoRA 投影](../src/gabbro/cpp/lora.h)支持二维 FP16 激活，输入宽度为 256 到 8192 之间的二次幂，最多 2048 行，输出至少 256 列。A 可为 FP16、BF16 或 FP32，秩为 4 的倍数且不超过 128。单行使用向量点积，多行按输入宽度和输出块数拆分归约。FP16 的第一步输出在扩展前舍入，第二步用 FP32 累加并在残差相加前转为 FP16。其他布局继续使用 MLX 矩阵乘法。

[向量与标签读出](../src/gabbro/cpp/embedding.h)用 Metal 归一化最后一个 token 的 2048 维表示。决策和重排接口从完整词表中选出 2 到 26 个标签，仅在这些标签上计算概率。MLX 仍负责结果数组和执行同步。
