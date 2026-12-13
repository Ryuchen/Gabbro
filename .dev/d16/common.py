from d11 import hybrid
from prefill import VIEW, ModelSettings, SchedulerConfig, VLMBatchedEngine


async def start():
    settings = ModelSettings(
        mtp_enabled=True,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
        **hybrid.settings(1024, "mixed"),
    )
    cfg = SchedulerConfig(
        prefill_step_size=4096,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    e = VLMBatchedEngine(
        str(VIEW), trust_remote_code=True, model_settings=settings, scheduler_config=cfg
    )
    with hybrid.prepare("mixed"):
        await e.start()
    lm = e._adapter._language_model
    if hasattr(e._adapter, "_omlx_mtp_depth_seed"):
        del e._adapter._omlx_mtp_depth_seed
    lm._omlx_mtp_depth_fixed = True
    lm._omlx_mtp_depth = 1
    from dataclasses import replace

    import mlx.core as mx

    for layer in lm.model.layers:
        if not layer.is_linear:
            continue
        g = layer.linear_attn
        st = g._omlx_ane_gdn_state
        assert st.bits == g.in_proj_qkv.bits and not st.b_outputs
        n = 1024
        w = mx.contiguous(
            mx.dequantize(
                st.weight[:n],
                st.scales[:n],
                st.biases[:n],
                bits=st.bits,
                group_size=st.group_size,
            )
        )
        mx.eval(w)
        g._omlx_ane_gdn_state = replace(
            st,
            cpu_outputs=n,
            cpu_weight=w,
            weight=st.weight[n:],
            scales=st.scales[n:],
            biases=st.biases[n:],
        )
    return e, lm
