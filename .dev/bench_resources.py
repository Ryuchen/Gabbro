"""Per-request macOS counters. Run inside a dedicated benchmark process."""

import asyncio
import ctypes as ct
import os
import resource
import tempfile
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

root = Path(__file__).resolve().parent
proc = ct.CDLL("/usr/lib/libproc.dylib", use_errno=True)
proc.proc_pid_rusage.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]


def snapshot():
    # rusage_info_v2 starts with a 16-byte UUID before its uint64 fields.
    values = (ct.c_uint64 * 20)()
    if proc.proc_pid_rusage(os.getpid(), 2, ct.byref(values)):
        raise OSError(ct.get_errno(), "proc_pid_rusage")
    return dict(
        pageins=values[6],
        rss=values[8],
        footprint=values[9],
        disk_read=values[18],
        disk_write=values[19],
    )


@contextmanager
def process_stats():
    before = snapshot()
    result = {"rss_start": before["rss"], "footprint_start": before["footprint"]}
    samples = [before]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.05):
            samples.append(snapshot())

    worker = threading.Thread(target=sample)
    worker.start()
    start = time.monotonic()
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    try:
        yield result
    finally:
        end = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = time.monotonic() - start
        stop.set()
        worker.join()
        after = snapshot()
        samples.append(after)
        for k in ("rss", "footprint"):
            result[k + "_peak"] = max(x[k] for x in samples)
            result[k + "_end"] = after[k]
        for k in ("disk_read", "disk_write", "pageins"):
            result[k] = after[k] - before[k]
        result.update(
            duration_s=elapsed,
            user_s=end.ru_utime - cpu.ru_utime,
            sys_s=end.ru_stime - cpu.ru_stime,
            samples=len(samples),
        )
        result["cpu_pct"] = 100 * (result["user_s"] + result["sys_s"]) / elapsed


def intervals(path):
    times = []
    with path.open() as f:
        for line in f:
            _, _, a, b, _ = line.split("\t", 4)
            if float(b) > float(a):
                times.append((float(a), float(b)))
    return sorted(times)


def coverage(times, start, end):
    last = start
    total = 0
    for a, b in times:
        total += max(0, min(end, b) - max(last, a))
        last = max(last, b)
    return 1000 * total


@asynccontextmanager
async def request_stats(lib, mx, trace, serial):
    """Use one installed Metal hook in an isolated serial benchmark. Trace holds mach-clock start and first."""
    if serial <= 0:
        raise ValueError("positive trace ID required")
    result = {}
    lib.gpu_mark(serial)
    try:
        with process_stats() as metrics:
            yield result
            end = lib.gpu_now()
    finally:
        lib.gpu_mark(0)
        mx.synchronize()
        with tempfile.TemporaryDirectory(dir=root / "tmp") as folder:
            path = Path(folder) / "buffers.tsv"
            while n := lib.gpu_flush(os.fsencode(path)):
                if n < 0:
                    raise OSError("metal log")
                await asyncio.sleep(0.01)
            times = intervals(path)
    metrics.update(
        gpu_ms=coverage(times, trace.start, end),
        gpu_prefill_ms=coverage(times, trace.start, trace.first),
    )
    result.update(
        metrics=metrics, gpu=times, start=trace.start, first=trace.first, end=end
    )
