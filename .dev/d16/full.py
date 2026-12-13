import asyncio
import sys
import time

import convert
import forward
from common import start
from prefill import D


async def main():
    if not sys.argv[1].isidentifier():
        raise ValueError("Choose a new tag")
    root = D / "results/d16"
    dest = root / (sys.argv[1] + ".jsonl")
    if dest.exists():
        raise FileExistsError(dest)
    e, lm = await start()
    try:
        longer = sys.argv[2:] == ["decode"]
        forward.suite(e, lm, "base", dest, longer)
        start_time = time.perf_counter()
        layout = convert.convert(lm)
        print("built", layout, time.perf_counter() - start_time)
        forward.suite(e, lm, "int", dest, longer)
    finally:
        await e.stop()


if __name__ == "__main__":
    asyncio.run(main())
