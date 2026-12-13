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
    from collections import Counter

    g = Counter()
    for k, (t, n) in new.items():
        if k in old:
            g[n] += (t - old[k][0]) / (end - start)
    if sum(g.values()) > 5:
        print(
            round(start, 3),
            round(end, 3),
            round(sum(g.values()), 2),
            [(n, round(f, 2)) for n, f in g.most_common(4) if f > 0.75],
            flush=True,
        )
    old = new
    start = end
