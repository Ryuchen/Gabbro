# M1 Max 累计版与官方对照

本机 Mac Studio，M1 Max 10 核 CPU、24 核 GPU、64 GiB 统一内存。运行环境为项目内 Python 3.11、MLX 0.32.5 及现有依赖。模型为 Qwen4-35B-A3B-oQ3e-mtp 兼容视图，模型库版本 95e250a45e26。只在该机器、该模型和单请求贪心条件下测试。

## 直接启动本地分支

```sh
cd /Volumes/T1000/Workplace/Github/omlx
local/m1max/serve
```

OpenAI 兼容地址为 http://127.0.0.1:18092/v1，可用 --port 另选端口。仅绑定本机。模型名为 Qwen4-35B-A3B-oQ3e-mtp。服务读取本机已校验的模型视图，开启 trust_remote_code，使用 .dev/m1max-integrated 独立配置。Ctrl-C 退出。不要和另一份模型实例并行跑性能测试。普通 omlx 入口不包含所有实验补丁。不加参数时使用 f5c33e53 累计配置。

## C++ 自适应 Decode Loop

在当前项目根目录执行下列命令，使用独立的 .dev/m1max-native 配置。测试时只启动一份服务，端口可另选。

```sh
local/m1max/serve --native-loop --port 18093
```

这次对照的 A 为 f5c33e53 累计配置，B 额外使用 --native-loop。两边沿用同一组累计优化。下文官方对照的 A / B 仅用于复现上一轮。新启动参数只影响本机单请求 Qwen4 的链式贪心 MTP。其他采样和带 logits 处理器的请求仍交给原引擎。不要在同一进程内热换模型、扩展并发或切换 MLX 流。

C++20 协程执行归一化、目标选择、接受前缀判断、停止与提交顺序，保留 oMLX 的模型前向、动态词表、缓存回滚和成本调度。深度 0 至 3 可以在同一协程内切换。2 至 4 行的目标验证按层和行数区分计算图，位置相关的注意力计算照常执行。每次 MTP 会话为每个宽度单独预热、捕获、复用，状态不跨请求共享。普通单步解码和更宽的复制窗口不复用这些层图。服务启用分页对齐时，可能触及缓存分块边界的验证窗口由原引擎提交，之后可恢复原生循环。服务退出时的 cycles 计数只覆盖链式验证。

在具备项目隔离环境、D32 原生库和模型的工作区副本中复现本次实验。需要新的 .dev/results/ab33 目录，脚本拒绝覆盖已有请求。原生库按本机 MLX ABI 构建。

```sh
.dev/run sh .dev/d8/build.sh
for arm in A1 B1 B2 A2
do
    local/m1max/ab "$arm" loop || exit 1
done
.dev/run python local/m1max/loop_results.py .dev/results/ab33
```

归档中的对应启动命令为 `sh .dev/my-release/local/m1max/serve --native-loop --port 18093`。归档包含编译好的 .dev/d8/_d8.so，无需重新编译。补丁 M1-Max-Native.patch 以 f5c33e53 为基准。

## 用归档启动

M1-Max-Native-arm64.zip 包含分支源码和适配本机的 18 个原生库及 Metal 文件，依赖原项目的隔离解释器、已安装依赖和模型。没有复制虚拟环境和模型权重。解压到项目 .dev 下的一个新子目录。在项目根目录运行以下命令，示例使用 .dev/my-release。

```sh
sh .dev/my-release/local/m1max/serve
```

启动器在解压目录连接已有项目虚拟环境和权重，复制少量模型描述与兼容文件。模型索引及文件大小由原有校验程序检查。启动器不会安装全局包、变更常驻服务或连接外部推理 API。使用了系统私有 API 和特定版本的 MLX 二进制，其他机器或系统需要重新编译并核验。

## 组合范围

- 早期研究、GPU 分析及 Prefill 实验源文件在 .dev 顶层、.dev/gpu 和 .dev/opt。D2 至 D31 的分阶段代码在 .dev/d序号 中，D13 的原始代码在 .dev/results/d13。只追踪选定的源码和说明。保留各阶段启用方式、对照方案和失败实验，历史脚本可能依赖当时的工作区和历史数据。
- 主分支代码包括 M1 GDN 数值处理、验证投影、MoE 路由与加权求和、预填分块和稀疏注意力等改动。两条本地 PR 分支都在本分支历史中。
- profile32.py 同时安装 D27 宽读取投影和验证优化、D28 QSA 72、D29 GDN r8/h16、D30 融合路由专家、D31 动态词表、成本调度和 GEMM 31。D25 和 D27 的控制器基类沿用，D31 的决策覆盖与之冲突的早期策略。主模型保留全词表验证。
- 原始精度、SSD PLE 和自适应深度上限 3 保留。默认启动不会强制全链路 INT8、重排权重或启用另一个互斥的 C++ 解码循环、固定深度、三端混合模式、替代量化格式或常驻全部 PLE 表。这些历史研究与已取消的尝试不计入 B 的实际执行路径。
- 对照测的是合并后的整体差异。部分优化本身在上游已经存在，不能把各阶段百分比相加。相同 8192 步长也不衡量选择不同步长的收益。

## 复测上一轮官方对照

在已有环境的项目副本内，使用新目录 .dev/ab32 和 .dev/results/ab32，保留原始输出。需要已配置好项目原生扩展的 CMake Makefiles 和中间对象。官方源码来自 git archive 固定提交，单独离线编译。按顺序启动全新进程。

```sh
local/m1max/official
local/m1max/build
for arm in A1 B1 B2 A2 A0
do
    local/m1max/ab "$arm"
done
.dev/run python local/m1max/results.py .dev/results/ab32
```

A0 只作无 MTP 的官方贪心输出参考。A1、A2 和 B1、B2 的每轮都先运行八个 32-token 预热，再运行八个 128-token 正式请求。A1 和 B1 使用同一顺序，B2 和 A2 一起反转输入次序。每条请求清空深度历史，禁用前缀命中。定时覆盖本地引擎和两边相同的测量开销，不含启动与网络。服务本身不安装能耗测量探针。

功率采样仅使用只读 SMC PSTR、IOReport 的 GPU Energy 和进程 rusage_info_v6。整机窗口包含其他进程。GPU、进程归因能量和整机能量各自独立报告，不能相加。PSTR 约每秒更新，10 Hz 读取不等于 10 Hz 传感器刷新。报告提供窗口敏感性检查。系统功率传感器含义可参阅 [SMC 传感器说明](https://github.com/sebhildebrandt/macos-smc/blob/main/docs/smc-keys.md)。
