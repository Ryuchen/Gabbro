# M1 Max 单请求加速实验 D25

在已配置的 oMLX 项目根目录运行，基于 5872dbca 和之前保留的本地修改。只支持当前 M1 Max 与项目内的 Qwen4-35B-A3B-oQ3e-mtp 兼容视图。权重位于 /Volumes/T1000/models/mlx-community。保持原有量化、FP16 激活和 SSD PLE。测试服务只监听本机，关闭请求缓存，最大并发 1，预填分块上限 8192。

## 试用

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d25/run .dev/d25/serve25.py --mode boost
```

客户端使用 http://127.0.0.1:18085/v1 和模型名 Qwen4-35B-A3B-oQ3e-mtp。按 Ctrl-C 停止。设置、日志和缓存留在项目 .dev 内。与原服务分开运行，做性能对照时请避免同时加载第二份模型。启动参数可用 --port 修改端口。

- auto 是此试验入口的默认值，使用直读 QSA 和原自适应 MTP，上限 3。
- boost 在 auto 基础上对开头连续 3 个草稿全部被接受的情况延后低深度探测，最多 32 次有效计时。首个拒绝后恢复原代价估算。
- fixed 使用直读 QSA 和固定深度 2，仅供特定长代码比较。paired 使用直读 QSA 和成对探测的自适应深度 2。
- 仅对符合条件的 QSA 调用走专用内核。首次命中会输出 D25 direct QSA active。所有分派只影响这个 Python 进程。短输入可能没有 QSA 调用。测试入口使用私有扩展，不能将内部选择标记 65 传入标准扩展。

## 复核

在相同 macOS 项目环境中用 .dev/d25/run .dev/d25/results25.py 从原始记录重建表格和 CSV，无需加载模型。归档中的 README.md、REPORT.md 分别为说明与结果。归档不包含权重、虚拟环境、编译产物、服务配置和服务日志。保留了先前实验的依赖源码和工作区补丁，当前目录无需再应用补丁。

要重跑计时，在工作区副本中使用空的 .dev/results/d25，保留 .dev/results/d19/serial.jsonl。需已有项目 .venv、模型兼容视图、原生扩展和 CMake build-default 中间文件，参见 .dev/d18/README.md 和 .dev/d23/README.md。若缺少 D23 库或 Metal 计时库，可依次运行 .dev/d23/run .dev/d23/build23.py 和 .dev/run sh .dev/gpu/build.sh。不要并行运行各项计时。计时文件以独占方式创建。

```sh
mkdir -p .dev/results/d25
.dev/d25/run -m pytest -q --confcutdir=.dev .dev/d25/test25.py
.dev/d25/run .dev/d25/bench25.py
.dev/d25/run .dev/d25/bench25.py verify
.dev/d25/run .dev/d25/bench25.py holdout
.dev/d25/run .dev/d25/results25.py
.dev/d25/run .dev/d25/smoke.py boost
```
