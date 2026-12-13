# M1 Max 只降低 FP16 精度的实验

Qwen4-35B-A3B-oQ3e-mtp，单请求，2026-12-13。仅在项目 .dev 目录独立运行。没有改动模型文件或默认服务。这里仅包含修正后的混合位宽测试。

## 精度覆盖

逐个检查主干和 MTP 投影的原始 MLX 数组引用。原 706 个低位投影继续使用同一份压缩权重、比例与偏置。其中 Q3 有 80 个、Q4 有 17 个、Q5 有 124 个、Q6 有 182 个、Q8 有 303 个。融合的门和上投影按一个计。嵌入表及磁盘映射 PLE 原样保留。FP32 的 GDN 递推状态原样传递，每个主干前向检查 30 个。

- 41 个 FP16 路由投影使用有符号 8 位权重。主干及 MTP 线性层的 FP16 输入按每 64 项动态量化为有符号 INT8。GPU 通过 Metal 读取原始压缩码，按组进行整数点积和偏置校正。CPU 对 QKV 前 1024 个输出使用 NEON SDOT，读取原位宽的权重，分组解包后计算。组内使用 INT32 累加，浮点合并各组。
- 每步之间以 INT8 加分组比例保存原 FP16 的 KV、索引键和卷积等缓存。下次计算前还原。原 FP32 及整数状态直接传递。没有量化 token ID、位置或离散索引。
- 194 个归一化和卷积模块的权重、60 个 A_log 和 dt_bias 向量、层输入及 FP16 logits 做 INT8 量化后再还原。ANE Z 投影保持原有 INT8 权重图，量化后仍通过 FP16 接口执行。归一化、卷积、注意力、Softmax、GDN 更新及部分中间值仍涉及浮点运算。已有低位权重关联的 FP16 比例和偏置保留原值。这一实验没有消除所有 FP16 指令或缓冲。
- 单元验证涵盖 3/4/5/6/8 位和原 FP16 路由、两组分组宽度、专家索引以及 CPU 5/6/8 位分支。Metal 相对解量化后 FP32 参考的最大绝对误差小于 0.00004。该误差只衡量内核计算，不衡量量化对模型质量的影响。

## 同机对照

直接逐 token 贪心调用主干，独立检查 MTP 草稿前向，未运行服务中的 MTP 验证循环。两种精度均先预热，先测基线再测实验。同步、缓存与有限值检查均有额外开销。基线为原始混合位宽和 FP16 激活，1024 行启用三端。实验也用三端，CPU、ANE 各记录 30 次。实验使用单独的 ANE planar 接口，原生记录落在 mlp 计数类别，实际计算的是 GDN 的 Z。

| 项目 | 基线 | 仅降 FP16 |
|---|---:|---:|
| 1024 tokens 首 token 时间，单轮 | 1.404 秒 | 25.188 秒 |
| 1024 tokens 输入数除以首 token 时间 | 729.29 tok/s | 40.65 tok/s |
| 1024 tokens MLX 峰值 | 18.07 GiB | 18.52 GiB |
| 64 tokens 代码生成，三轮 tok/s | 36.00 / 62.64 / 61.84 | 11.21 / 14.58 / 14.24 |
| 代码生成中位速度 | 61.84 tok/s | 14.24 tok/s |

53 和 1024 tokens 两道检索题均答对，含终止符的 token 序列一致。代码输入为 44 tokens，三轮各生成 64 tokens，两个配置在第 32 个生成 token 开始分歧。未评估通用质量。自定义内核替代了部分原有融合计算，且缓存逐步打包和还原。差距反映这个原型的总开销，不能直接归为 INT8 硬件本身的速度。

## 复测

依赖现有 oMLX 项目内的虚拟环境、.dev/run、.dev/d11、.dev/prefill.py、扩展和本地权重。仓库根目录执行，使用新标签避免覆盖已有数据。不要以 Python -O 运行。

```sh
.dev/run clang -O3 -mcpu=apple-m1 -dynamiclib -fblocks .dev/d16/packed.c -o .dev/d16/packed.dylib
.dev/run python .dev/d16/test.py
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/d16/full.py repeat
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/d16/full.py repeat_code decode
.dev/run python .dev/d16/check.py
```

check.py 检查归档中的 run.jsonl 和 longer.jsonl。trial 0 为预热。sizes 只统计转成 8 位的缓存及其比例，不包含保留的 FP32 状态。归档不包含权重、二进制、服务配置或凭据。
