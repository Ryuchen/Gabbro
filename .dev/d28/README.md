# M1 Max 单请求实验 D28

在 Mac Studio 的本地 oMLX 项目根目录运行。需要已有项目内虚拟环境、MLX 扩展和其 CMake 构建目录、D23 直读库、Metal 计时库、Qwen4-35B-A3B-oQ3e-mtp 兼容视图。工作区基于 5872dbca 及已有改动。环境与模型准备见归档中的 D23、D25、D27 说明。本机已编译好私有库，日常试用只需运行下方入口。

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d28/run .dev/d28/serve28.py --mode packed
```

OpenAI 兼容端点 http://127.0.0.1:18088/v1，模型名 Qwen4-35B-A3B-oQ3e-mtp。仅绑定本机，Ctrl-C 退出。--mode direct 回到 D27 refresh 的直读预填路径，也是这个独立入口的默认值。两者沿用相同的自适应 MTP 上限 3、原始混合量化、FP16 激活、SSD PLE、8192 步长和单请求设置。只在进程中替换匹配形状的内核，未启动额外的常驻服务。服务无计时探针，可以跨请求保留控制器历史。避免同时运行多个模型实例。

## 数据复核

在项目中运行 .dev/d28/run .dev/d28/results28.py，从原始记录重建报告和两份 CSV。也可在解压目录用 Python 3.11 或更高版本直接运行 .dev/d28/results28.py，只需标准库。主 CSV 包含正式请求，kernel.csv 包含两轮算子测量。预热记录保存在 JSONL 中。基准使用内置输入，未打包个人请求、权重、服务配置、二进制库或模型的输出文本。

## 重新测量

用同一工作区的副本及空的 .dev/results/d28，保留 D19 serial.jsonl 和 D25 verify.jsonl。计时文件以独占方式创建。先关闭用到同一份私有库的实验服务。编译器和链接器参数来自项目已有的本机构建目录。D28 扩展与 D23 分开构建。归档中的历史补丁用于查阅，勿重复套用。

```sh
mkdir -p .dev/results/d28
.dev/d28/run .dev/d28/build28.py
.dev/d28/run .dev/d28/micro28.py shuffle
.dev/d28/run .dev/d28/micro28.py pack
for trial in screen confirm depth long steady
do
  .dev/d28/run .dev/d28/bench28.py "$trial" || break
done
.dev/d28/run -m pytest -q .dev/d28/test28.py
.dev/d28/run -m pytest -q tests/test_qwen4_eager_dispatch.py tests/test_qwen4_qsa_sparse_gqa.py -k 'eager or sparse_gqa_native'
.dev/d28/run .dev/d28/smoke.py packed
.dev/d28/run .dev/d28/results28.py
```

65 至 73 是私有扩展内的选择编号。实际每块为 64 个键，不能在官方扩展中传入这些编号。65 为 D23，66 为 SIMD 交换索引，67 增加整块分支，68 为交换索引加 V 成对读取。69 从 65 起仅改 V 读取，70 同时改 Q 和 V，71 仅限制循环展开，72 为 69 加 71，73 为 70 加 SIMD 屏障。服务仅允许选择 65 与 72。
