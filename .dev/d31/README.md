# D31 · Mac Studio M1 Max 本地实验

基于 oMLX 工作区 5872dbca 和此前的本地修改。新增实验均在 .dev 中。依赖本机项目内虚拟环境、Qwen4-35B-A3B-oQ3e-mtp 兼容视图、MLX 扩展、D28 的注意力库与 Metal 计时库。模型视图、编译条件见 D23、D25、D27、D28 说明。归档可独立复核数字，重新测量需具备上述工作区和模型。

## 启动本机服务

```sh
cd /Volumes/T1000/Workplace/Github/omlx
.dev/d31/run .dev/d31/serve31.py --mode all
```

OpenAI 兼容端点为 http://127.0.0.1:18091/v1。用模型名 Qwen4-35B-A3B-oQ3e-mtp、temperature=0 测试。只绑定本机，Ctrl-C 退出。端口可用 --port 指定。一次只启动一份。使用本地模型视图，开启 trust_remote_code。参数保存在 .dev/d31/runtime 内。每个补丁在服务进程内生效，退出后不改变其他启动入口。

| --mode 参数 | 功能 |
|---|---|
| base | 默认基线，D28 packed QSA，D27 refresh |
| reuse | 动态草稿词表，复用历史中的高编号 token |
| cost | 按本机实测成本和实际接受量选择 MTP 深度 |
| combo | reuse 加 cost |
| gemm | 只替换长输入的专家投影 |
| all | combo 加 gemm |

服务参数为单请求、原模型混合量化、FP16 激活、SSD PLE、预填步长 8192、自适应 MTP 深度上限 3、关闭前缀缓存。只在贪心草稿路径缩小词表。服务允许控制器跨请求保留历史。基准按请求清除深度历史，便于配对比较。新内核仅在匹配的 3-bit 专家布局和至少 8192 条路由时使用。私有变体编号不能传给项目原生扩展。

## 数据复核

在项目内运行 .dev/d31/run .dev/d31/results31.py。也可在解压目录运行 python3 .dev/d31/results31.py，使用 Python 3.11 或以上版本和标准库。输出位于 .dev/results/d31。报告表格、M1-Max-oMLX-D31.csv 和 kernel.csv 由脚本重建。正文分析对应归档的本次测量。原始 JSONL 包含预热、生成 ID 及 Metal 时间线。HTTP 记录只含固定测试题响应和用量。未包含模型权重、服务配置和编译出的二进制库。

## 在项目副本中重测

保留 .dev/results/d19/serial.jsonl、.dev/results/d25/verify.jsonl、.dev/results/d25/holdout.jsonl 及 .dev/results/d30/repeat.jsonl。准备空的 .dev/results/d31，避免覆盖本机原始记录。构建脚本复用项目原生扩展已有的 CMake Makefiles、对象文件和 Metal 编译参数，写到 .dev/lib/d31。更换工具链或模型后应重新构建、回放、校准，不要复用本次时间常量。解压工具若未保留可执行权限，先恢复 .dev/run 和 .dev/d31/run 权限。

```sh
mkdir -p .dev/results/d31
for trial in dynamic reuse cost fresh confirm
do
    .dev/d31/run .dev/d31/bench31.py "$trial"
done
.dev/d31/run .dev/d31/build31.py
.dev/d31/run .dev/d31/edge31.py
.dev/d31/run .dev/d31/replay31.py
.dev/d31/run .dev/d31/bench31.py long
.dev/d31/run -m pytest -q .dev/d31/test31.py
.dev/d31/run -m pytest -q tests/test_qwen35_moe_weighted_sum.py tests/test_mlx_lm_mtp_patch.py -k 'sorted_affine or greedy_verify_targets or depth_choice or depth_transition or coarse_draft_head or coarse_head or moe_weighted_sum'
.dev/d31/run .dev/d31/smoke.py base
.dev/d31/run .dev/d31/smoke.py all
.dev/d31/run .dev/d31/results31.py
```

测量时关闭本项目其他实验模型实例。按顺序运行，预热与复用缓存的区别见报告。勿用 python -O，脚本用断言检查设备、内核路径和逐 token 结果。
