# M1 Max 三端推理分工实验

2026-12-13，Qwen4-35B-A3B-oQ3e-mtp。仅用于同机 A/B，采用项目内现有开发环境、私有 ANE 接口与已编译的 oMLX 扩展。未改动服务。第 0 层实测 GDN 的 QKV、Z、B、A 输出宽度分别为 8192、4096、32、32，均为 Q8。模型 40 个主干层，每 4 层依次为 3 个 GDN 层和 1 个带 QSA 的注意力层。每层均含稀疏 MoE。

## 复测

将包内 .dev/results/d13 下的两个脚本放入已有开发项目对应位置，依赖上一轮双端 8 位实验中的 .dev/d11 和 .dev/prefill.py。当前工作区已有这些文件。仓库根目录依次执行，使用新标签避免覆盖旧数据。

```sh
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/results/d13/probe.py repeat13
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -u .dev/results/d13/model.py model13repeat
```

## 算子

measure2.jsonl 使用真实权重和随机 FP16 激活。随机轮换，3 轮预热、15 轮计时。Z 为单独的门控投影，GPU 走 MLX Q8，ANE 走有符号 INT8 权重的 FP16 输入图，CPU 走 MLX FP16 矩阵乘。4 行时 ANE 补至 32 行。计时包含数据布局转换、提交和等待，不含编译及初始化。这些是实际路径的比较，不可当作芯片峰值之比。三种路径相对 GPU 的数值偏差见 rel_l2。

GDN 为整组输入投影，gpu 是纯 GPU，cpu_0 为 GPU 加 ANE，cpu_N 为 CPU 额外承担前 N 个 QKV 输出通道。CPU 通过 Accelerate BNNS 做 FP16 乘法，按 8 份分配，输入来自同一个 2048 维向量。2048 行的 gpu、cpu_0、cpu_256、cpu_512、cpu_1024、cpu_2048 中位耗时分别为 17.24、12.53、12.30、11.90、11.23、14.40 ms。1024 是所测候选中最好的一档。这里没有计入其余网络计算。counts 是单次独立验证的计数，不对应 15 次稳态的中位数。

## 全模型

cpu13.jsonl 在同一进程，代码提示 2049 tokens、生成 16 tokens、缓存零命中，预热一轮后交替四轮。fused 为上一轮双端 8 位权重。three 用 CPU 承担 1024/8192 的 QKV 输出，GPU 用 Q8 处理余下 7168 个输出和 B/A，ANE 处理 Z，均以 FP16 激活计算。CPU 单独保存的 30 份 FP16 切片共 120 MiB，两种模式计时都保留这些权重。每个 three 请求均断言 30 次三端调用的 GPU 权重为 8 位，见 cpu_calls。widths 只拦截双端函数，三端不经过该函数。原生计数中三个设备的时间存在重叠。

| 分工 | 预填充中位 tok/s | 首 token 中位 ms | 首 token 平均 ms |
|---|---:|---:|---:|
| GPU + ANE | 770.85 | 2658.3 | 2671.45 |
| GPU + ANE + CPU | 793.50 | 2582.2 | 2639.45 |

三端赢 3/4 轮，第 2 轮慢 86.8 ms。预填充中位吞吐提高 2.94%，平均吞吐提高 1.35%。两组分别稳定生成 this code path 和 this function。第 0 层三端 QKV 与 GPU 的相对 L2 误差约 0.0096%。需要多语料、长上下文和质量评估，无法推断解码加速。原始数据含本次合成代码续写。

参考 [Apple 的 ANE Transformer 优化研究](https://machinelearning.apple.com/research/neural-engine-transformers) 与 [MLX 统一内存说明](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)。
