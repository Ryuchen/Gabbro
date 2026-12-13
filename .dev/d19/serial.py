import asyncio
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d17/base"))
from common import OUT, D, baseline, load, save
from engine import Trace, _run_single_test, first, ids

import omlx
from omlx.engine.vlm import VLMBatchedEngine
from omlx.model_settings import ModelSettings
from omlx.scheduler import SchedulerConfig


async def main():
    assert Path(omlx.__file__).parent == D / "d17/base/omlx"
    s = ModelSettings(
        mtp_enabled=False,
        activation_fp16_enabled=True,
        qwen4_ple_ssd_offload=True,
        trust_remote_code=True,
    )
    cfg = SchedulerConfig(
        prefill_step_size=4096,
        max_num_seqs=1,
        completion_batch_size=1,
        prefill_speed_priority=True,
        decode_fairness=False,
    )
    e = VLMBatchedEngine(
        str(D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp"),
        trust_remote_code=True,
        model_settings=s,
        scheduler_config=cfg,
    )
    await e.start()
    try:
        if sys.argv[1:] == ["long"]:
            from cases import digest, qa, questions

            base = {r["case"]: r for r in load("stock")}
            with (OUT / "serial-long.jsonl").open("x") as f:

                def emit(name, r):
                    assert base[name]["prompt"] == r["prompt"]
                    print(name, first(base[name]["ids"], r["ids"]), r.get("gen_tps"))
                    save(f, dict(**r, case=name))

                for name, m in (await questions()).items():
                    emit(name, await qa(e, m))
                for j in (1, 2, 3):
                    for profile in ("code_python", "novel_en"):
                        p = ids(e, 4096, profile, j)
                        t = Trace(e)
                        r = await _run_single_test(t, p, 128, len(p))
                        assert len(t.ids) == 128 and not r["cached_tokens"]
                        emit(profile + str(j), dict(**r, ids=t.ids, prompt=digest(p)))
            return
        refs = baseline()
        rows = load("both", "d19")
        with (OUT / "serial.jsonl").open("x") as f:
            for j in (1, 2, 3):
                for profile in ("novel_en", "code_python"):
                    p = ids(e, 512, profile, j)
                    t = Trace(e)
                    r = await _run_single_test(t, p, 128, len(p))
                    assert len(t.ids) == 128 and not r["cached_tokens"]
                    matched = {
                        row["mode"]: first(row["ids"], t.ids)
                        for row in rows
                        if row["trial"] == j and row["profile"] == profile
                    }
                    print(
                        profile,
                        j,
                        r["gen_tps"],
                        first(refs[profile, j], t.ids),
                        matched,
                    )
                    save(
                        f,
                        dict(**r, ids=t.ids, profile=profile, trial=j, matched=matched),
                    )
    finally:
        await e.stop()


if __name__ == "__main__":
    asyncio.run(main())
