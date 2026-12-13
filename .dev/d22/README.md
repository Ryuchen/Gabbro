# M1 Max 门控内核复核

在已配置的 oMLX 项目根目录运行。脚本使用项目内环境以及现有的 Qwen4-35B-A3B-oQ3e-mtp 兼容视图。当前分支已有工作区补丁，无需重复应用。包内没有模型、密钥、预编译文件、原始中间张量或虚拟环境。

## 试用

```sh
.dev/d22/run .dev/d22/trial22.py --mode metal --file .dev/d22/sample.txt --tokens 32
```

可将 sample.txt 换成自己的 UTF-8 提示文件。base 按 8K 分块，tiled 仅对门控按 8K 分块，metal 在当前预填块为 8,193 至 16,384 行时启用专用内核。一次只启动一个进程。输入连同模板最多 16,384 个 token，最后一个输入 token 留给生成阶段。短提示使用原路径。终端中的 chunks 是实际分块，gates 是替换的调用数，完整的整段实验应显示 70。试用入口未预热，速度不能与预热后的报告直接比较。

内核专用于 M1 Max、batch 1、FP16 激活、2,048 输入维度、group size 64 的 8-bit affine 门控。只预展开形状为 32×2048 和 1×2048 的门控权重，权重来自当前模型。权重变更须重新 prepare。install22.py 的上下文会在退出时恢复类方法，限独立进程使用。试用固定 MTP 深度 1。8K 参考取自 8,192 + 8,191 行的 16K 请求。其他长度若对照尾块更短，MLX 可能采用不同归约方式，不能据此保证任意长度与原模型的每种分块结果相同。

## 核验已有记录

```sh
.dev/run python .dev/d22/check22.py
```

只依赖标准库。校验 Metal 调度边界、三层真实回放、40 层张量、8 次整机测量与前轮输出，重新生成表格。CSV 中 first 为空表示与 D20 的 8K 分块结果相同。延迟差为当前行减去相应参考，负值表示首 token 更早。dispatch.tsv 第一列是输出宽度乘以 100000 加输入行数。probe.log 中 −1 代表 8K 分块，0 代表原整段路径，正数是内核沿输入通道的分段数量。

## 从头重跑

使用项目副本与空的 .dev/results/d22 目录，保留前轮依赖及 D20、D21 参考结果，具体前置条件见 .dev/d18/README.md。原始张量仅保存在项目 .dev/tmp/d22/gates.safetensors，大小约 390 MiB，用完可删除。独占创建的结果文件不能重复写入。每项实验串行执行。

```sh
mkdir -p .dev/results/d22
.dev/run sh .dev/gpu/build.sh
.dev/d22/run .dev/d22/dispatch.py
.dev/d22/run .dev/d22/capture.py
.dev/d22/run .dev/d22/probe22.py
.dev/d22/run .dev/d22/bench22.py
.dev/d22/run .dev/d22/bench22.py fast
.dev/d22/run .dev/d22/verify_layers.py
.dev/d22/run .dev/d22/compare22.py
.dev/d22/run .dev/d22/compare22.py repeat
.dev/d22/run .dev/d22/replay22.py
.dev/d22/run -m pytest -q --confcutdir=.dev .dev/d22/test_metal22.py
.dev/run python .dev/d22/check22.py
```
