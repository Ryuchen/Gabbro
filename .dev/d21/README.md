# M1 Max 复核步骤

本包是已有 oMLX 项目的增量实验。当前工作区已经含有本轮脚本及以前的修改。脚本保持原有的项目隔离方式，仅在本地进程内临时修改 MLX 层调用。不要在现有工作区重复覆盖结果或将实验上下文直接用于并发服务。包中没有模型、预编译库、虚拟环境和题库正文。

在项目根目录执行以下命令，从原始记录重新核对 45 次请求、16K 分叉位置、门控差异、逐层匹配和无探针复测。score.py 只依赖 Python 标准库。

```sh
.dev/run python .dev/d21/score.py
```

复现实机测量需要同一台已配置的 Mac、.dev/checkpoints 中的模型视图、MLX 和本地扩展。详见 .dev/d18/README.md 和 .dev/d20/README.md。使用项目副本，保留 .dev/results/d20，创建空的 .dev/results/d21。各实验顺序执行。

```sh
.dev/d21/run -m pytest -q --confcutdir=.dev .dev/d21/test_gates.py
.dev/d21/run .dev/d21/trace21.py
.dev/d21/run .dev/d21/trace21.py gdn
.dev/d21/run .dev/d21/tasks.py off
.dev/d21/run .dev/d21/tasks.py mtp
.dev/d21/run .dev/d21/probe.py
.dev/d21/run .dev/d21/confirm21.py shared
.dev/run python .dev/d21/score.py
```

trace21.py 保存原始两种分块下的输入输出误差。加 gdn 参数时只拆分 GDN 门控。probe.py 还拆分共享专家门控，比较 40 层的 160 个张量，随后独立回放第 0 层 GDN。confirm21.py 只在整段预填时启用门控分块，不再做层级比较。两种 16K 长输入均固定 MTP 深度 1。shared.json 的 metrics 中 0 表示全张量逐元素相等，trace.json 和 retiled.json 的 first0 使用从 0 开始的行号。

tasks.py 的 off 和 mtp 分别测量关闭 MTP、原自适应和成对采样。CSV 中 j 是组内任务编号，turn 从 0 开始，ok 是中文选项或整个工具任务判定，代码不评分。first 从 1 开始，空值表示所有输出 token 都相同。sha 是输入 token 序列的 SHA-256。工具只对白名单 mode 读取固定的本地测试数据，模型不能指定路径或执行命令。复测时若调度或模型发生变化，历史断言可能不再成立。
