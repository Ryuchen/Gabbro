import time, psutil, sys


def sample():
    d = {}
    for p in psutil.process_iter(["cpu_times", "name"]):
        c = p.info["cpu_times"]
        if not c:
            continue
        d[p.pid] = (c.user + c.system, p.info["name"] or "")
    return d


def category(name):
    if "Virtualization" in name:
        return "virtualization"
    if "python" in name.lower():
        return "python"
    if name in ("WindowServer", "kernel_task"):
        return name
    return "other"


old = sample()
start = time.monotonic()
for i in range(int(sys.argv[1])):
    time.sleep(0.25)
    new = sample()
    end = time.monotonic()
    hits = sorted(
        [
            ((t - old[k][0]) / (end - start), category(n))
            for k, (t, n) in new.items()
            if k in old
        ],
        reverse=True,
    )
    print(
        round(start, 5),
        round(end, 5),
        *[v for f, n in hits[:4] for v in (round(f, 3), n)],
        flush=True,
    )
    old = new
    start = end
