import asyncio

import mlx.core as mx
from common20 import measure, out, save
from engine import first, session
from policy import prefill_step


async def main():
    with (out / "long.jsonl").open("x") as f:
        async with session(stock=True) as (e, _):
            sched = e._engine.engine.scheduler
            for j, size, prof in [
                (0, 4096, "code_python"),
                (1, 8192, "code_python"),
                (2, 8192, "novel_en"),
                (1, 16384, "code_python"),
                (2, 16384, "novel_en"),
            ]:
                ref = None
                base = 4096 if size < 16384 else 8192
                space = (
                    mx.device_info()["max_recommended_working_set_size"]
                    - mx.get_active_memory()
                )
                choice = prefill_step(size - 1, base, space)
                steps = [base, choice] if j else [base]
                for step in steps if j != 2 else steps[::-1]:
                    sched.config.prefill_step_size = step
                    r = await measure(e, prof, j, size, 32 if j else 8)
                    if ref is None:
                        ref = r["ids"]
                    pos = first(ref, r["ids"])
                    print(
                        prof,
                        j,
                        size,
                        step,
                        r["chunks"],
                        r["ttft_ms"],
                        r["processing_tps"],
                        round(r["peak_memory_bytes"] / 2**30, 3),
                        pos,
                    )
                    save(f, dict(**r, step=step, base=base, space=space, first=pos))


if __name__ == "__main__":
    asyncio.run(main())
