# Gabbro 本机验证

先按[构建说明](../src/gabbro/README.md#构建和边界)准备 MLX SDK。所有命令从仓库根目录执行。

    make check
    make check-kernels MODEL=/path/to/Qwen4-35B-A3B-oQ3e-mtp

第一条命令验证本机构建、CLI、设备信息、管理页和服务接口。第二条检查硬件不匹配时的拒绝逻辑、GDN 状态和真实权重下的路由专家输出。更换权重后需要重新验证数值一致性。
