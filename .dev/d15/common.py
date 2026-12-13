from prefill import VIEW,D,ModelSettings,VLMBatchedEngine,SchedulerConfig
from d11 import hybrid

async def start():
    settings=ModelSettings(mtp_enabled=True,activation_fp16_enabled=True,qwen4_ple_ssd_offload=True,trust_remote_code=True,**hybrid.settings(1024,'int8'))
    cfg=SchedulerConfig(prefill_step_size=4096,max_num_seqs=1,completion_batch_size=1,prefill_speed_priority=True,decode_fairness=False)
    e=VLMBatchedEngine(str(VIEW),trust_remote_code=True,model_settings=settings,scheduler_config=cfg)
    with hybrid.prepare('int8'):
        await e.start()
    lm=e._adapter._language_model
    if hasattr(e._adapter,"_omlx_mtp_depth_seed"): del e._adapter._omlx_mtp_depth_seed
    lm._omlx_mtp_depth_fixed=True
    lm._omlx_mtp_depth=1
    return e,lm
