import asyncio
import hashlib
import json
import time
from collections import Counter
from contextlib import asynccontextmanager
from unittest.mock import patch
from uuid import UUID

from accelerated import Accelerated
from core import OUT, D
from d11 import hybrid

from omlx.admin.benchmark import _generate_prompt, _run_single_test
from omlx.engine.vlm import VLMBatchedEngine
from omlx.model_settings import ModelSettings
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.scheduler import SchedulerConfig


class Adaptive(Accelerated):
    def reset(self):
        super().reset()
        self.depths = Counter()
        self.cpp = 0

    def step(self, b, s, **kwargs):
        k = s.drafts.size
        ctrl = s.controller
        self.depths["copy" if s.copy_drafts else str(k)] += 1
        if ctrl is None and s.depth == 1:
            self.cpp += 1
            return super().step(b, s, **kwargs)
        if ctrl is None or k != 1 or ctrl.cur != 1 or s.copy_drafts or kwargs:
            self.controller.close()
            return self.verify(b, s, **kwargs)
        depth = s.depth
        before = s.stats.accepts
        t = time.perf_counter()
        s.depth, s.controller = 1, None
        try:
            super().step(b, s)
        finally:
            s.depth, s.controller = depth, ctrl
        self.cpp += 1
        ctrl.observe(1, s.stats.accepts - before, 1000 * (time.perf_counter() - t))

    def select(self, e, mode):
        self.reset()
        a = e._adapter
        if hasattr(a, "_omlx_mtp_depth_seed"):
            del a._omlx_mtp_depth_seed
        lm = a._language_model
        lm._omlx_mtp_depth = 1 if mode == "one" else 2
        lm._omlx_mtp_depth_fixed = mode != "auto"
        assert bg._mtp_depth_fixed(a) == (mode != "auto")
        assert bg._resolve_mtp_chain_depth(a)[1] == lm._omlx_mtp_depth


@asynccontextmanager
async def session(stock=False):
    cfg = SchedulerConfig(
        prefill_step_size=4096,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    s = ModelSettings(
        mtp_enabled=True,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
        **({} if stock else hybrid.settings(2048, "mixed")),
    )
    e = VLMBatchedEngine(
        str(D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"),
        trust_remote_code=True,
        model_settings=s,
        scheduler_config=cfg,
    )
    if stock:
        await e.start()
    else:
        with hybrid.prepare("mixed"):
            await e.start()
    try:
        if stock:
            lm = e._adapter._language_model
            lm._omlx_mtp_depth = 1
            lm._omlx_mtp_depth_fixed = True
            assert bg._mtp_depth_fixed(e._adapter)
            yield e, None
            return
        native = await asyncio.get_running_loop().run_in_executor(
            e._engine._mlx_executor, Adaptive, e, e._adapter._language_model
        )
        try:
            yield e, native
        finally:
            native.close()
    finally:
        await e.stop()


def ids(e, n, profile, trial):
    with patch("omlx.admin.benchmark.uuid.uuid4", return_value=UUID(int=42 + trial)):
        return _generate_prompt(e.tokenizer, n, profile)


class Trace:
    def __init__(self, e):
        self.e = e
        self.ids = []

    async def stream_generate(self, **kwargs):
        stream = self.e._engine.stream_outputs

        async def collect(*args, **kw):
            async for r in stream(*args, **kw):
                self.ids.extend(r.new_token_ids)
                yield r

        with patch.object(self.e._engine, "stream_outputs", collect):
            async for part in self.e.stream_generate(**kwargs):
                self.last = part
                yield part


async def speed(e, native, prompt, mode, tokens):
    native.select(e, mode)
    trace = Trace(e)
    r = await _run_single_test(trace, prompt, tokens, len(prompt))
    assert not r["cached_tokens"] and r["completion_tokens"] == tokens
    assert len(trace.ids) == tokens, (len(trace.ids), tokens)
    return dict(
        **r,
        mode=mode,
        depths=dict(native.depths),
        cpp=native.cpp,
        **native.info(),
        ids=trace.ids,
        sha=hashlib.sha256(
            json.dumps(trace.last.text, ensure_ascii=False).encode()
        ).hexdigest(),
    )


def first(a, b):
    return next(
        (i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y),
        None if len(a) == len(b) else min(len(a), len(b)) + 1,
    )


async def main():
    async with session() as (e, native):
        modes = ["one", "two", "auto"]
        with (OUT / "mtp.jsonl").open("x") as f:
            for j in range(4):
                for profile in ["code_python", "novel_en"] if j else ["code_python"]:
                    prompt = ids(e, 512, profile, j)
                    for mode in modes[j % 3 :] + modes[: j % 3]:
                        r = await speed(e, native, prompt, mode, 128 if j else 32)
                        print(j, profile, mode, r["gen_tps"], r["depths"], r["cpp"])
                        print(
                            json.dumps(dict(**r, trial=j, profile=profile)),
                            file=f,
                            flush=True,
                        )


if __name__ == "__main__":
    asyncio.run(main())
