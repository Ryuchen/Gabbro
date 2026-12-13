# M1 Max 本地复核

在已配置的 oMLX 项目根目录执行。当前工作区已经应用本次补丁。D20 补丁只包含相对本轮开始时工作区的增量，依赖之前的 M1 FP16 修复。D20 的 NAX 测试补丁独立存放。若需从当前 Git 基点重建完整源码，可在独立的 5872dbca 副本中仅应用包内的 workspace-D20.patch。请勿在已有改动的工作区重复应用或覆盖结果。

## 试用

```sh
.dev/d18/run .dev/d20/chat.py --mode both --prompt "用 Python 写一个归并排序函数" --tokens 128
```

可将 both 改成 base、paired 或 batch。对应原版自适应深度、成对采样、减少异步提交，both 同时使用后二者。仅作用于本次单请求进程，退出时释放模型。使用本地 Qwen4 权重，开启 FP16 激活及 PLE SSD，禁用思考，温度为零。没有启用长输入动态分块或更换权重布局。避免与已加载同一模型的服务争用内存。

## 核验记录

```sh
.dev/run python .dev/d20/verify.py
```

只依赖标准库，按 D19 上游关闭 MTP 的输出重新核对短输入的全部 token，检查长输入分叉点、BF16 差异计数、MoE 回放误差并生成 CSV。CSV 中 decode 是带探针的测试，confirm、split 为无探针复测。step 在 decode 是探针记录编号，在长输入是调度器配置。chunks 是实际分块，first 从 1 起算，空白表示无分叉。长输入的参照是同组较小分块，短输入参照是相同提示的上游关闭 MTP。decode.csv 保存各次提交计数，压缩包不含约 161 MiB 的原始命令日志。旧记录保存在本机 .dev/results/d20。

## 实机复测

需要本机的项目内 MLX 环境、原生扩展、本地模型兼容视图及 D18 依赖，见 .dev/d18/README.md。包内没有模型、运行环境或预编译文件。使用项目副本并保留 .dev/results/d19/serial.jsonl，准备空的 .dev/results/d20 目录。计时文件使用独占创建。以下步骤依次执行。

```sh
.dev/run sh .dev/gpu/build.sh
.dev/d18/run -m pytest -q --confcutdir=.dev .dev/d20/test_local.py
.dev/d18/run .dev/d20/check_bf.py
.dev/d18/run .dev/d20/long.py
.dev/d18/run .dev/d20/decode.py
.dev/run python .dev/d20/stats.py
.dev/d18/run .dev/d20/replay20.py
.dev/d18/run .dev/d20/confirm.py
.dev/d18/run .dev/d20/confirm.py --split
.dev/run python .dev/d20/verify.py
```

check_bf 直接在同一份内核头上比较启用与不启用 M1 特化的 BF16 结果。verify 校验了这台机器的已知观测值。更换芯片、MLX 或模型后，断言可能不再成立。脚本仅用于实验，依赖项目内接口。
