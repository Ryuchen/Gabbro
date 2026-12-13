import asyncio
import time
import json
import sys
import importlib
import traceback
from pathlib import Path
import mlx.core as mx
from common import start,D
import convert
import forward

async def main():
    e,lm=await start()
    root=D/'results/d15'
    dest=root/(sys.argv[1]+'.jsonl')
    if dest.exists():raise FileExistsError(dest)
    try:
        job='base'
        while job!='done':
            try:
                importlib.reload(forward)
                importlib.reload(convert)
                if job=='build':
                    t=time.perf_counter()
                    layout=convert.convert(lm)
                    print('built',layout,time.perf_counter()-t)
                    job='int'
                    continue
                print('begin',job)
                forward.suite(e,lm,job,dest)
                if job=='base':
                    job='build'
                    continue
                break
            except Exception:
                traceback.print_exc()
                if job=='build':raise
                if '--retry' not in sys.argv:raise
                for _ in range(120):
                    f=root/'resume'
                    if f.exists():
                        job=f.read_text().strip()
                        f.unlink()
                        break
                    await asyncio.sleep(1)
                else:raise
    finally:
        await e.stop()
if __name__=='__main__':asyncio.run(main())
