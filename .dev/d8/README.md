# Qwen4 单请求 C++ Decode 实验

本目录是 oMLX 项目内的独立原型。需要当前工作区的源代码、本地 .dev/run、.venv、.dev/checkpoints/Qwen4-35B-A3B-oQ3e-mtp 及其模型分片。源码包不包含模型、依赖或编译产物。已在基于 5872dbca 的 feature/qwen4-m1-max-prefill 工作区、Apple M1 Max、CPython 3.11、MLX 0.32.5、nanobind 3.1.0 上验证。只在已配置的项目根目录执行以下命令。

## 使用

编译和单元测试均不需要联网。已编译的工作区可直接试用流式生成。

```sh
.dev/run sh .dev/d8/build.sh
.dev/run env PYTHONPATH="$PWD/.dev/d8" python -m pytest -q --confcutdir=.dev/d8 .dev/d8/test_native.py
.dev/run python .dev/d8/run.py --tokens 128 --prompt '为什么月亮会有不同的形状？'
```

正式对照先各预热一次，再交替顺序。每个标签只能使用一次。文本提示由内置 benchmark 生成。--chat-test 另测三条实际聊天请求，允许 EOS 提前停止。--prompt 使用单条聊天路径，只在终端输出，不写入基准结果。

```sh
.dev/run python -u .dev/d8/run.py repeat01 --chat-test
.dev/run python .dev/d8/summarize.py .dev/results/d8/repeat01.jsonl --final
```

使用 --variants plain graph native 可以只测速度。check 会额外同步每个子图的输出，不能用作测速。结果保存在 .dev/results/d8/。--final 校验默认的 24 条正式请求和 6 条聊天请求。自定义实验省略 --final。

首次两行验证时，Metal 内核自检会执行并分离首次计算图。因此从自检完成后的下一次验证开始捕获。短回答可能在初始化阶段就已经结束。终端中的 Native loops、cycles 和 graph reuses 分别表示启动的原生协程数、验证周期数和 29 个完整 GDN 层的子图复用总次数。

源码包带有本次基准数据 .dev/results/d8/final.jsonl，解压到已存在的工作区时请避免覆盖同名结果。执行 .dev/run python .dev/d8/report.py 可离线复核该数据并生成报告。

## 实现范围

- graph.cpp 从完整 MLX 惰性图中提取有序节点、常量、输出形状和多输出关系，按新输入构建新的 MLX 张量。它保留原始 primitive 的执行流，禁止在不同模型、不同权重或不同执行流之间复用。
- layers.py 捕获 29 个完整的 GDN 层和 10 个 QSA 层各自的前后两个片段。模型的 PLE 层、位置相关的注意力计算与非两行窗口继续走已有路径。回滚元数据必须绑定到当前请求的卷积和循环状态。
- loop.h 使用 C++20 协程执行贪心 MTP。它拼接输入，调用主干，计算归一化后的目标 token，判断接受前缀和结束位置，更新下一步输入，选择下一草稿，调用缓存提交，最后挂起并交付这一批 token。提交失败时不得产出本轮结果。
- controller.py 负责 Python 回调接口、统计和输出队列。模型前向、MTP 候选打分、上下文复制提议、停止序列匹配与缓存操作仍依赖 oMLX。预填充和最初两个 token 的初始化沿用原版。每个验证周期恢复同一个原生协程。
- run.py 只用于独立进程内的单请求实验。它临时替换该进程的层调用与 MTP 验证入口，结束后恢复。不能直接导入共享服务器使用。模型路径、分支和 MLX 的内部接口均有版本依赖。

## 限制

固定 MTP 深度 1、温度 0、无额外 logits 处理器、无提交边界对齐、无集群。尚未覆盖动态深度、随机采样、请求交错、线上缓存复用或多模态。原生层保留自首次捕获以来的权重引用，不能热换模型。没有安装服务、修改系统配置或向仓库提交代码。
