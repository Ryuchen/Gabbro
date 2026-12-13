"""Run local UTF-8 prompts in one session and report per-request resources."""

import argparse
import asyncio
import importlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from bench_resources import request_stats
from hot24 import HotRows
from install23 import install
from micro23 import mx, use_extension


async def main(args):
    fast = use_extension() if args.direct else None
    from engine import session
    from measure23 import Request, lib
    from overlap import observe_ple
    from stats24 import summarize

    lib.gpu_install()
    async with session(stock=True) as (e, _):
        e._engine.engine.scheduler.config.prefill_step_size = 8192
        layer = e._adapter._language_model.model.layers[1]
        lang = importlib.import_module(type(layer).__module__)
        bank = (
            HotRows(layer.ple.ple_embedding.ngram_embedding)
            if args.mode == "hot"
            else None
        )
        for counter, path in enumerate(args.file, 1):
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError("Empty prompt")
            p = e.tokenizer.apply_chat_template(
                [dict(role="user", content=text)],
                enable_thinking=False,
                tokenize=True,
                add_generation_prompt=True,
            )
            if len(p) > 16384:
                raise ValueError("Limit including template is 16384 input tokens")
            if bank is not None:
                bank.reset_stats()
            trace = Request(e)
            mx.reset_peak_memory()
            with (
                install(fast) if args.direct else nullcontext([]) as hits,
                observe_ple(lang, layer, args.mode, bank) as events,
            ):
                async with request_stats(lib, mx, trace, counter) as usage:
                    async for r in trace.stream_generate(
                        prompt=p,
                        temperature=0.0,
                        top_p=1.0,
                        skip_cache_store=True,
                        benchmark_trace=True,
                        max_tokens=args.tokens,
                    ):
                        print(r.new_text, end="", flush=True)
            print()
            ttft = usage["first"] - usage["start"]
            duration = usage["end"] - usage["first"]
            row = dict(
                serial=counter,
                profile="file",
                mode=args.mode,
                ttft_ms=ttft * 1000,
                processing_tps=len(p) / ttft,
                gen_tps=len(trace.ids) / duration if duration else None,
                peak_memory_bytes=mx.get_peak_memory(),
                events=events,
                **usage,
            )
            if bank is not None:
                row["hot"] = bank.snapshot()
            summary = summarize(row)
            summary.update(
                input_tokens=len(p),
                outputs=len(trace.ids),
                chunks=trace.last.benchmark_prefill_chunks,
                direct_calls=len(hits),
            )
            print(json.dumps(summary, allow_nan=False), file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, nargs="+", type=Path)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--mode", choices=("base", "pending", "hot"), default="hot")
    args = parser.parse_args()
    if args.tokens < 1 or not all(p.is_file() for p in args.file):
        parser.error("Invalid input")
    asyncio.run(main(args))
