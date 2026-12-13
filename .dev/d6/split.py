from analysis import *
import bisect
from statistics import mean


def join(tag, gpu):
    rows = list(load(tag))
    readings = [s.strip().split(",") for s in (root / (gpu + ".csv")).open()][1:]
    gpu_t = [float(z[0]) for z in readings]
    gp = [list(map(int, z[2:])) for z in readings]
    i = 0
    for r in map(json.loads, (root / (tag + ".jsonl")).open()):
        for z in r["cycles"]:
            t, end = z[:2]
            x = rows[i]
            i += 1
            assert x["trial"] == r["trial"] and x["profile"] == r["profile"]
            x["serial"] = r["serial"]
            x["time"] = t
            j = bisect.bisect_left(gpu_t, (t + end) / 2)
            if 0 < j < len(gp):
                diffs = [a - b for a, b in zip(gp[j], gp[j - 1])]
                x["p6"] = (
                    round(100 * diffs[6] / sum(diffs), 2) if sum(diffs) > 0 else None
                )
            else:
                x["p6"] = None
            x["big"] = round(x["ptime"] / x["usage"] * 100, 2)
            x["ghz"] = round(x["pclocks"] / x["ptime"], 3) if x["ptime"] else 0
            x["ipc"] = round(x["pinst"] / x["pclocks"], 3) if x["pclocks"] else 0
            x["load"] = (
                round(100 * x["busy"] / (x["busy"] + x["idle"]), 1)
                if x["busy"] + x["idle"]
                else None
            )
            yield x


def display(d):
    for i in sorted(set(x["serial"] for x in d)):
        cells = [x for x in d if x["serial"] == i]
        for group in [
            [x for x in cells if x["ms"] <= 40],
            [x for x in cells if x["ms"] > 40],
        ]:
            if not group:
                continue
            print(
                i,
                group[0]["tps"],
                len(group),
                round(group[0]["time"], 1),
                *[
                    round(mean(x[k] for x in group if x[k] != None), 2)
                    if any(x[k] != None for x in group)
                    else "-"
                    for k in "ms gpu queued empty cpu inst big ghz ipc load p6 page_wait".split()
                ],
            )


if __name__ == "__main__":
    data = list(join(*sys.argv[1:]))
    display(data)
    with (root / (sys.argv[1] + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
