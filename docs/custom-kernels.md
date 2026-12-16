# Gabbro 本机内核

构建脚本 [build-quant](../src/gabbro/build-quant) 只编译两个 Metal 源文件。

- [sparse_gqa_attention.metal](../src/gabbro/metal/sparse_gqa_attention.metal) 处理稀疏分组查询注意力。
- [ane_hybrid.metal](../kernels/quant_matmul/csrc/ane/ane_hybrid.metal) 为本机 ANE 准备输入。[Objective-C++ 桥接](../kernels/quant_matmul/csrc/ane/ane_hybrid.mm) 负责提交和回收请求。

主模型的 3 位和草稿模型的 4 位专家投影在运行时编译。短输入使用 [expert_gather.h](../src/gabbro/cpp/expert_gather.h) 中的向量内核，128 行起使用 [prompt_gemm.h](../src/gabbro/cpp/prompt_gemm.h) 中的分块矩阵内核。

编译产物位于项目的 .dev/cpp 目录。运行方式见[本机验证](TESTING.md)。

[路由投影](../src/gabbro/cpp/verify.h)在 M1 Max 上按输入行数选择 FP32 累加顺序。单行和主模型逐 token 验证使用向量点积。普通多行输入在 2–32、33–96、97–160、161–2048、2049 行及以上分别使用 16、8、4、2、1 段。超过 32 行后，FP16 路由权重与量化投影共用分块内核，跳过解包。调整分段会改变舍入结果，运行 `make check-kernels MODEL=模型目录` 可对照 MLX 逐元素检查切换边界。
