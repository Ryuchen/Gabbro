import asyncio
import ctypes
import json
import os
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx
from common20 import D, measure, save
from engine import Trace, _run_single_test, ids, session

out = D / "results/d23"
lib = ctypes.CDLL(str(D / "gpu/times.dylib"))
lib.gpu_now.restype = ctypes.c_double
now = lib.gpu_now


class Request(Trace):
    async def stream_generate(self, **kwargs):
        self.start = now()
        self.first = None
        async for part in super().stream_generate(**kwargs):
            if self.first is None and part.completion_tokens:
                self.first = now()
            yield part


def refs():
    rows = map(json.loads, (D / "results/d20/long.jsonl").read_text().splitlines())
    return {
        r["profile"]: r["ids"]
        for r in rows
        if r["prompt_tokens"] == 16384 and r["step"] == 8192
    }


@contextmanager
def observe(e):
    from mlx_vlm.models.qwen4_exp import language as lang

    times = []

    def wrapper(fn, name):
        def measured(obj, x, *args, **kwargs):
            if x.shape[1] < 1024:
                return fn(obj, x, *args, **kwargs)
            start = now()
            y = fn(obj, x, *args, **kwargs)
            times.append([name, start, now(), x.shape[1]])
            return y

        return measured

    with ExitStack() as stack:
        for cls, key, name in [
            (lang.Qwen4ExpNGramEmbedding, "_call_host", "ple_host"),
            (lang.Qwen4ExpModel, "__call__", "forward"),
        ]:
            stack.enter_context(
                patch.object(cls, key, wrapper(getattr(cls, key), name))
            )
        yield times


async def main():
    lib.gpu_install()
    tag = "detail" if os.getenv("MLX_MAX_OPS_PER_BUFFER") == "0" else "native"
    expected = refs()
    async with session(stock=True) as (e, _):
        layers = e._adapter._language_model.model.layers
        print(
            mx.device_info()["device_name"],
            mx.__version__,
            [i for i, b in enumerate(layers) if "ple" in b],
        )
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        await measure(e, "code_python", 0, 1024, 12)
        with (out / (tag + ".jsonl")).open("x") as f:
            for i, (profile, j) in enumerate([("novel_en", 2), ("code_python", 1)], 1):
                p = ids(e, 16384, profile, j)
                t = Request(e)
                lib.gpu_mark(i)
                with observe(e) as times:
                    row = await _run_single_test(t, p, 32, len(p))
                lib.gpu_mark(0)
                mx.synchronize()
                while n := lib.gpu_flush(os.fsencode(out / (tag + ".tsv"))):
                    if n < 0:
                        raise OSError("trace write failed")
                    await asyncio.sleep(0.01)
                print(
                    tag,
                    profile,
                    row["ttft_ms"],
                    t.last.benchmark_prefill_chunks,
                    t.ids == expected[profile],
                    [(k, round((b - a) * 1000, 1)) for k, a, b, _ in times],
                )
                save(
                    f,
                    dict(
                        **row,
                        profile=profile,
                        serial=i,
                        ids=t.ids,
                        times=times,
                        start=t.start,
                        first=t.first,
                        chunks=t.last.benchmark_prefill_chunks,
                    ),
                )
                assert not row["cached_tokens"] and t.ids == expected[profile]


if __name__ == "__main__":
    asyncio.run(main())
