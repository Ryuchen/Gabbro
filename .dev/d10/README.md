# M1 Max 单请求实验复现

适用于当前仓库 feature/qwen4-m1-max-prefill，基于 5872dbca 和上轮保留的工作区变更。实验目录在 Git 忽略范围内。归档中的 workspace.patch 是重现环境所需的既有工作区差异快照。在本机现有工作区无需重复应用。只附实验代码、原始数值和报告。请使用已有的项目内 .venv、.dev/run、模型视图和 CMake 的 build-default 构建目录。二进制、缓存和权重不在归档中。

## 单请求试用

从仓库根目录执行。默认 all 保留上一轮三项融合。tuned 在此基础上更改线程组。q3 另需 11.25 GiB 权重副本，仅用于研究。它们都是在独立进程中临时切换的模式。不要使用 Python -O，也不要导入常驻服务。只支持当前模型布局、MTP 固定深度 1、FP16、贪心和单请求。

```sh
.dev/run python -u .dev/d9/run.py --chat-mode tuned --tokens 128 --prompt '给出二分查找的 Python 实现'
```

## 复测

如本机已有 .dev/d8/_d8.so 和 .dev/lib/d10 下的扩展则可省略两行构建命令。第二行依赖原 attention 扩展的 CMake Makefiles、对象文件和 Metal 编译器。编译只写 .dev/lib/d10。仅 long.py 和 qsa.py 导入私有 QSA 扩展。设备探针源码见 .dev/gpu/device.m。

```sh
.dev/run sh .dev/d8/build.sh
.dev/run python .dev/d10/build_qsa.py
.dev/run env PYTHONPATH="$PWD/.dev/d9:$PWD/.dev/d8:$PWD" HF_HUB_OFFLINE=1 python -m pytest -q --confcutdir=.dev .dev/d9/test_q3.py .dev/d9/test_mixed.py .dev/d8/test_native.py
.dev/run python .dev/d10/groups.py
.dev/run python -u .dev/d9/run.py occ2 --variants audit_tuned all tuned --tokens 128 --reps 3
.dev/run python .dev/d10/qsa.py
.dev/run python -u .dev/d10/long.py long2
.dev/run python -u .dev/d10/long.py warm2 warm
.dev/run python -u .dev/d9/run.py layout2 --variants audit_q3 tuned q3 --tokens 128 --reps 3
.dev/run python .dev/d9/summarize.py .dev/results/d9/occ2.jsonl
.dev/run python .dev/d9/summarize.py .dev/results/d9/layout2.jsonl
.dev/run python .dev/d10/validate.py occ2 layout2 long2 warm2
```

顺序运行，避免其他 GPU 负载。请求测试需用新标签。微基准重跑会更新 .dev/results/d10 下相应的 JSON 文件。只复核本轮记录可直接使用 .dev/run python .dev/d10/validate.py。

## 数据约定

- .dev/results/d9/occupancy 和 layout 各自做配对对照。trial=0 为审计或预热。cycles 记录验证耗时、线程 CPU 毫秒、输出 ID、草稿长度和复制标记。Q3 测试两个模式持有同一份重排副本，使用独立的 C++ 图。q3_active 表明是否走重排内核。pack_s 和 packed_bytes 是累计量。
- .dev/results/d10/router.json 以 SIMD 组数和每组处理行数命名。hc5.json 和 hc6.json 的键依次为 down 每组行数、up 输出数、线程数、是否使用成对的 up 内核。时间单位为每步微秒。
- qsa.json 记录微基准毫秒。long.jsonl 含校验和第一轮长输入实验。warm.jsonl 的 trial=0 为额外预热，后面三轮交替顺序。prefill.csv 汇总两份文件中的 8K 和 16K。tile=64 表示原始路径，65 是试验扩展内部的分派编号，两者实际使用的分块都为 64×64。请勿把 65 写入 oMLX 配置。
- 读取项目内核模板用到私有接口。修改上游版本后需要重新校验。实验不处理热切换、其他模型、并发或低内存回退。
