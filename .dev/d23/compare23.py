import asyncio
from unittest.mock import patch

from micro23 import mx, use_extension


async def main():
    fast = use_extension()
    from common20 import measure, save
    from engine import session
    from measure23 import observe, out, refs

    old = fast.sparse_gqa_attention
    async with session(stock=True) as (e, _):
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        await measure(e, "code_python", 0, 1024, 12)
        with (out / "compare.jsonl").open("x") as f:
            for profile, j in [("novel_en", 2), ("code_python", 1)]:
                modes = ["base", "direct"] if j == 2 else ["direct", "base"]
                for i, mode in enumerate(["audit"] + modes + modes[::-1]):
                    calls = []

                    def run(*args, mode=mode, calls=calls, **kw):
                        assert (
                            kw == dict(key_tile=64, dimension_tile=64)
                            and args[0].shape[1] == 16
                            and args[0].dtype == mx.float16
                        )
                        y = old(
                            *args, **dict(kw, key_tile=65 if mode == "direct" else 64)
                        )
                        if mode == "audit":
                            z = old(*args, **dict(kw, key_tile=65))
                            assert mx.array_equal(
                                z.view(mx.uint8), y.view(mx.uint8)
                            ).item()
                        calls.append((args[0].shape[2], args[5]))
                        return y

                    with (
                        observe(e) as times,
                        patch.object(fast, "sparse_gqa_attention", run),
                    ):
                        row = await measure(e, profile, j, 16384, 32)
                    ple_ms = sum(
                        1000 * (b - a) for k, a, b, n in times if k == "ple_host"
                    )
                    save(f, dict(**row, mode=mode, seq=i, calls=calls, ple_ms=ple_ms))
                    print(
                        profile,
                        mode,
                        row["ttft_ms"],
                        round(ple_ms, 1),
                        len(calls),
                        row["ids"] == refs()[profile],
                    )
                    assert (
                        len(calls) >= 40
                        and row["ids"] == refs()[profile]
                        and row["chunks"] == [8192, 8191]
                    )


if __name__ == "__main__":
    asyncio.run(main())
