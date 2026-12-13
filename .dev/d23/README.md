# M1 Max 单请求稀疏注意力与专家投影实验

适用于当前已配置的 oMLX 项目。基于 5872dbca 和此前保留的工作区变更。实验只写项目内 .dev。归档中的 workspace-D20.patch 是先前的差异快照，在本机工作区无需重复应用。包内没有虚拟环境、模型权重、原始激活或编译产物。运行前确认当前目录为项目根目录。

## 本机试用

```sh
.dev/d23/run .dev/d23/trial23.py --mode direct --file .dev/d22/sample.txt --tokens 32
```

可换成 UTF-8 文件。输入含模板上限 16,384 个 token，最后一枚留给生成阶段。base 使用原有的内核，direct 在 M1 Max 上遇到符合条件的 QSA 调用时临时切换。终端中的 direct_calls 记录命中次数。短输入可能为零。每次启动单独加载模型，试用速度不能直接与预热实验比较。请在独立进程使用，不要把该入口导入常驻服务。没有更改全局包、模型或线上服务设置。

真实 key 和维度分块均为 64。私有扩展用 65 表示新分派，不能向其他版本传入这个编号。单个 SIMD 组处理一行查询的八个头，FP16 输入，FP32 累加，按原顺序遍历稀疏块与因果尾部。仅用于 16 个 Q 头、2 个 KV 头、头维 256、每行 512 个块的布局。依赖模型原有的选择器保证每行按时间顺序提供有效块。MoE 扫描与该试用入口隔离。D22 整段门控实验没有启用。

## 核验归档

使用项目内环境执行以下命令。检查程序从 Metal 记录重新计算统计量，核对输入分块、参考输出、轮次、微基准和测试记录，重建 CSV。

```sh
.dev/run python .dev/d23/check23.py
```

## 从头重跑

在有相同工作区的项目副本内，使用空的 .dev/results/d23 目录，保留 .dev/results/d20/long.jsonl。需已有项目内虚拟环境、模型兼容视图、原生扩展和 CMake Makefiles 的 build-default 中间文件，详见 .dev/d18/README.md。两个编译脚本复用本项目原生扩展的编译参数和对象文件，在 .dev/lib/d23 与 .dev/lib/d23moe 生成独立库。不要并行运行各项计时，也不要使用 python -O。模型测试以独占方式创建结果文件。

```sh
mkdir -p .dev/results/d23
.dev/run sh .dev/gpu/build.sh
.dev/d23/run .dev/d23/build23.py
.dev/d23/run .dev/d23/build_moe.py
.dev/d23/detail .dev/d23/measure23.py
.dev/d23/run .dev/d23/measure23.py
.dev/d23/run .dev/d23/stats23.py
.dev/d23/run .dev/d23/modules23.py
.dev/d23/run .dev/d23/micro23.py
.dev/d23/run .dev/d23/compare23.py
.dev/d23/run -m pytest -q --confcutdir=.dev .dev/d23/test23.py > .dev/results/d23/unit.log
.dev/d23/run .dev/d23/moe23.py
.dev/run python .dev/d23/check23.py
```

measure23 在单独的测试进程安装 Metal 计时钩子。native 保留默认调度，detail 通过 MLX_MAX_OPS_PER_BUFFER=0 拆分命令缓冲区。modules23 在模块边界同步。compare23 每类提示先对每次 QSA 输出进行逐字节检查，之后交替测端到端时间。moe23 在实际推理中插入投影和 QSA 回放，返回原始输出，回放请求的总耗时不计入端到端对照。原始计时以毫秒记录，Metal 时间戳以秒记录。
