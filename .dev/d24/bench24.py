import asyncio
import importlib
import sys

import mlx.core as mx
from bench_resources import coverage, request_stats
from common20 import D, measure, save
from engine import _run_single_test, ids, session
from hot24 import HotRows
from measure23 import Request, lib, refs
from overlap import observe_ple

out = D / "results/d24"


async def one(e, layer, profile, j, mode, idx, cache):
    lang = importlib.import_module(type(layer).__module__)
    prompt = ids(e, 16384, profile, j)
    t = Request(e)
    with observe_ple(lang, layer, mode, cache) as events:
        async with request_stats(lib, mx, t, idx) as usage:
            r = await _run_single_test(t, prompt, 32, len(prompt))
    metrics = usage["metrics"]
    times = usage["gpu"]
    data = dict(
        **r,
        mode=mode,
        profile=profile,
        serial=idx,
        events=events,
        ids=t.ids,
        chunks=t.last.benchmark_prefill_chunks,
        **usage,
    )
    if cache is not None:
        data["hot"] = cache.snapshot()
    print(
        mode,
        profile,
        r["ttft_ms"],
        r["gen_tps"],
        round(metrics["disk_read"] / 2**20),
        [
            (k, round((b - a) * 1000), round(coverage(times, a, b)), *rest)
            for k, a, b, *rest in events
            if k != "io"
        ],
        data.get("hot"),
    )
    assert (
        t.ids == refs()[profile]
        and not r["cached_tokens"]
        and data["chunks"] == [8192, 8191]
    )
    return data


async def main():
    lib.gpu_install()
    tag = sys.argv[1]
    async with session(stock=True) as (e, _):
        layers = e._adapter._language_model.model.layers
        layer = layers[1]
        tab = layer.ple.ple_embedding.ngram_embedding
        print(type(tab), tab.dims, len(tab.shard_sizes), tab.shard_offsets[-1])
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        await measure(e, "code_python", 0, 1024, 12)
        bank = HotRows(tab, compact=tag != "resident")
        with (out / (tag + ".jsonl")).open("x") as f:
            for i, job in enumerate(sys.argv[2:], 1):
                mode, p = job.split("-")
                profile, j = ("novel_en", 2) if p == "en" else ("code_python", 1)
                assert mode in ("base", "async", "pending", "hot") and p in ("en", "py")
                bank.reset_stats()
                save(
                    f,
                    await one(
                        e, layer, profile, j, mode, i, bank if mode == "hot" else None
                    ),
                )


if __name__ == "__main__":
    asyncio.run(main())
