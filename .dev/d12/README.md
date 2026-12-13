# M1 Max 双端 8 位权重实验

Qwen4-35B-A3B-oQ3e-mtp，单请求，30 层 GDN 投影，2048 tokens 分块。使用项目内已有的环境与模型视图。在 oMLX 仓库根目录运行。

```sh
.dev/run qwen4 --ane int8 --mtp prose --ane-trace
```

OpenAI 兼容 API 监听 http://127.0.0.1:18082/v1 。首次请求加载模型。Ctrl+C 关闭。仅在单模型、单请求实验中使用，诊断和编译拦截在进程内生效。Apple 私有 ANE 接口可能随系统变化。去掉 --ane-trace 可关闭计数。原始 .dev/run qwen4 保持不变。

| --ane 参数 | GPU QKV | ANE Z | 共享输入 |
|---|---|---|---|
| mixed | 原有 Q5、Q6、Q8 | INT8 权重 | FP16 |
| int8 | 仿射 Q8 | INT8 权重 | FP16 |
| int8-a8 | 仿射 Q8 | INT8 权重 | 先做 INT8 分组量化，再还原为 FP16 |
| fp16 | 原有 Q5、Q6、Q8 | FP16 权重 | FP16 |

查看 GDN GPU Q8 行的 gpu_q8 和 ANE_MEASURE 行的 gpu_bits、gdn.operations、ane0_eval_ns、gpu_qmm_ns。完整块每块应为 30 次。短请求没有完整块时计数为零。GPU 仿射 Q8 采用无符号码、每 64 项一组的比例和偏置。5、6 位权重仅重打包，不重新拟合，也不恢复原模型量化前的精度。ANE 采用按输出通道缩放的有符号 INT8 权重。激活和输出接口为 FP16。独立运行的 B/A 投影仍使用原始输入。未改动模型磁盘文件、专家权重、QSA、短尾和 Decode。

## 复测

串行执行。换用新标签可保留已有结果。smoke 会覆盖同名自测结果，自动关闭测试服务。summary 复核归档中的固定标签。

```sh
.dev/run env PYTHONPATH="$PWD/.dev:$PWD" HF_HUB_OFFLINE=1 python -m pytest -q --confcutdir=.dev .dev/d12/test_dual8.py
.dev/run python -u .dev/d11/bench.py dual8repeat --kind int8 --length 2049 8193 --modes mixed fused a8 --reps 2
.dev/run python -u .dev/d11/smoke.py int8
.dev/run python -u .dev/d11/smoke.py int8-a8
.dev/run python -u .dev/d9/run.py dual12w8repeat --ane int8 --profiles code_python --length 2049 --tokens 128 --variants all --reps 2
.dev/run python -u .dev/d9/run.py dual12repeat --ane int8-a8 --profiles code_python --length 2049 --tokens 128 --variants all --reps 2
.dev/run python .dev/d12/summary.py
```

如需在原开发环境重编独立 C++ 图扩展，运行 .dev/run sh .dev/d8/build.sh。归档中的 .dev/results/d11/base.patch 和 hybrid.patch 按此顺序对应此前在 5872dbca 上的源码改动。当前工作区已有这些修改，无需再次应用。本次新增和更新的脚本位于 Git 忽略的 .dev 下。归档只含开发脚本、补丁和测试数据，需配合已有虚拟环境、扩展和本地权重使用。
