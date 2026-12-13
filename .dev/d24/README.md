# M1 Max 单请求 PLE 实验

适用于当前已配置的 oMLX 项目。基于 5872dbca 和保留的工作区变更。脚本和缓存只写项目内 .dev。归档中的 workspace-D20.patch 是先前的差异快照，本机工作区无需重复应用。包内没有虚拟环境、权重、原始 PLE 行或预编译文件。

## 试用

在项目根目录执行下列命令。两个输入在同一个独立进程中使用同一份模型与热点行，命令会同时启用 D23 的直读 QSA。去掉 --direct 就使用当前工作区的原 QSA。输入可替换为自己的 UTF-8 文件，含模板最多 16,384 个 token。头一次加载模型有额外开销，试用入口的时间仅供诊断。

```sh
.dev/d24/run .dev/d24/trial24.py --mode hot --direct --file .dev/d22/sample.txt .dev/d24/changed.txt --tokens 32
```

可选 base 使用已有预取，pending 在当前块的读取尚未完成时额外提交前层 GPU 工作，hot 再保留 PLE 量化行。热点缓存使用 32 MiB 保留预算，包含数组中的行号、时间戳、权重、缩放和偏置。预算不含 Python 对象头、临时排序与合并缓冲、原有的预取队列和系统文件缓存。缓存可被 macOS 压缩或换出，不执行内存锁定。只作用于本机模型一次至少 1,024 个索引的批量组装。额外 GPU 提交只针对至少 1,024 个输入的块。短提示和小批解码继续走原路径。

入口只用于单请求独立进程，按表隔离，不可在运行中替换权重。通过上下文临时替换类方法，退出时恢复。子线程只处理 NumPy 行，所有 MLX 工作由原执行线程发起。模型的预取锁、两个待处理块和退出时队列回收逻辑沿用当前项目。缓存未写回权重，未保存到磁盘。输出流为模型回复，错误流为每次请求的 JSON 指标。命令退出后释放进程内缓存。

## 复核已有记录

```sh
.dev/d24/run .dev/d24/check24.py
```

核对参考 ID、请求顺序、分块、缓存命中与内存限额，从命令缓冲区的时间区间重算 GPU 时间并导出逐请求 CSV。对照只包含 oMLX 官方提示。中文样例在 trial.log 中单独记录，不参与速度比较。

## 重跑

需使用已配置项目的副本，保留 .dev/results/d20/long.jsonl、模型视图、.dev/gpu/times.dylib 和原生扩展。详见 .dev/d18/README.md 及 .dev/d23/README.md。下面命令假设空的 .dev/results/d24 目录，模型实验以独占方式创建 JSONL。请串行执行，不使用 python -O。独立进程的系统文件缓存状态可能不同。

```sh
mkdir -p .dev/results/d24
.dev/run sh .dev/gpu/build.sh
.dev/d24/run -m pytest -q --confcutdir=.dev .dev/d24/test24.py >.dev/results/d24/unit.log
.dev/d24/run .dev/d24/bench24.py overlap base-en async-py async-en base-py base-en async-py
.dev/d24/run .dev/d24/bench24.py resident hot-en hot-py base-en pending-en hot-en hot-py pending-py base-py hot-en pending-en base-en base-py pending-py hot-py
.dev/d24/run .dev/d24/bench24.py compact hot-en hot-py hot-en hot-py
.dev/d24/run .dev/d24/trial24.py --mode hot --direct --file .dev/d22/sample.txt .dev/d24/changed.txt --tokens 32 >.dev/results/d24/trial.log 2>&1
.dev/d24/run .dev/d24/check24.py
```

overlap 观察原路径和无条件提交。resident 使用 64 位索引的首版缓存，开头两条填充，之后三种配置交错并反向重复。关闭缓存的对照不访问已保留的行，同进程中缓存本身仍占内存。compact 另启进程验证 32 位索引。两组请求不应直接视作配对速度实验。试用中的 hot 默认采用紧凑索引。CSV 中 first 代表每个进程每种提示首次出现，前面都已用 1,024 个 token 做过一次引擎预热。没有清理 macOS 文件缓存。

## 资源字段

- cpu_s 为进程用户态与内核态 CPU 秒之和。cpu_pct 以一个核心为 100%。采样线程的消耗包括在内。
- footprint_peak 与 rss_peak 取进程起点、约每 50 毫秒的采样点与结束点的最大值，可能漏掉短峰。peak_memory_bytes 为 MLX 的单次请求峰值。统一内存的这些数字有重叠。
- disk_read 和 disk_write 取 macOS proc_pid_rusage 的进程计数差。planned_bytes 只包含 PLE 批量读取函数传给 pread 的计划长度。calls 为计划读取段数。文件缓存、缺页、读取合并和其他 I/O 都会影响二者的关系。
- gpu_ms 与 gpu_prefill_ms 分别为整条请求和首 token 前，该进程 Metal 命令缓冲区起止时间区间的并集。gpu_gap_ms 为首 token 前没有这些区间覆盖的时间，可能包含排队或 CPU 工作。
- assemble_ms 为 PLE 行组装工作区间的并集。ple_exposed_ms 为额外 GPU 提交及 gather 主机调用未被 Metal 时间区间覆盖的时长。它不是纯 SSD 服务时长，不能直接等同于 TTFT 收益。
- requested、hits 与 distinct_reads 分别为查找行数、命中已有行数和按块去重后需底层读取的行数。相同块内首次出现的重复行只读一次，因而三项不一定相加相等。retained_bytes 为保留的数组字节数。
