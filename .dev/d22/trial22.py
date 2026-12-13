import argparse
import asyncio
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from common20 import D
from engine import Trace, session
from gates import tiled
from install22 import install, prepare


async def main(args):
    text = args.file.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Empty prompt")
    assert (D / "checkpoints/Qwen4-35B-A3B-oQ3e-mtp").is_dir()
    async with session(stock=True) as (e, _):
        p = e.tokenizer.apply_chat_template(
            [dict(role="user", content=text)],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
        )
        if len(p) > 16384:
            raise ValueError(
                f"{len(p)} input tokens, maximum is 16384 including template"
            )
        layers = e._adapter._language_model.model.layers
        sched = e._engine.engine.scheduler
        sched.config.prefill_step_size = 8192 if args.mode == "base" else 16384
        if args.mode == "metal" and len(p) > 8193:
            packed = await asyncio.get_running_loop().run_in_executor(
                e._engine._mlx_executor, prepare, layers
            )
            ctx = install(layers, packed)
        elif args.mode == "tiled":
            ctx = tiled(layers)
        else:
            ctx = nullcontext([])
        t = Trace(e)
        start = time.perf_counter()
        ttft = None
        with ctx as hits:
            async for r in t.stream_generate(
                prompt=p,
                temperature=0.0,
                top_p=1.0,
                skip_cache_store=True,
                benchmark_trace=True,
                max_tokens=args.tokens,
            ):
                if ttft is None and r.completion_tokens:
                    ttft = (time.perf_counter() - start) * 1000
                print(r.new_text, end="", flush=True)
        print()
        print(
            f"{args.mode} input={len(p)} chunks={t.last.benchmark_prefill_chunks} gates={len(hits)} output={len(t.ids)} ttft_ms={ttft}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--tokens", default=128, type=int)
    parser.add_argument("--mode", choices=("base", "tiled", "metal"), default="metal")
    args = parser.parse_args()
    if args.tokens < 1 or not args.file.is_file():
        parser.error("Provide an existing text file and a positive output length")
    asyncio.run(main(args))
