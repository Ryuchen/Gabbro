# Gabbro 本机内核

构建脚本 [build-quant](../src/gabbro/build-quant) 只编译三个 Metal 源文件。

- [sparse_gqa_attention.metal](../src/gabbro/metal/sparse_gqa_attention.metal) 处理稀疏分组查询注意力。
- [gather_qmm.metal](../src/gabbro/metal/gather_qmm.metal) 处理量化专家计算。
- [ane_hybrid.metal](../kernels/quant_matmul/csrc/ane/ane_hybrid.metal) 为本机 ANE 准备输入。[Objective-C++ 桥接](../kernels/quant_matmul/csrc/ane/ane_hybrid.mm) 负责提交和回收请求。

编译产物位于项目的 .dev/cpp 目录。运行方式见[本机验证](TESTING.md)。
