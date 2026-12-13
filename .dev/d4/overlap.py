from omlx.patches import qwen35_moe_routed_decode as rd
import mlx.core as mx
from collections import defaultdict, Counter
import json
from pathlib import Path
from statistics import mean

trace = []
window = rd.routed_window


def traced(p, x, ids, scores):
    trace.append((id(p), ids))
    return window(p, x, ids, scores)


def prepare():
    rd.routed_window = traced


def switch(e, routing):
    trace.clear()


def audit(e, v):
    pass


def summarize(profile, variant, sha):
    # Collect only after the generation stream has finished.
    per = defaultdict(list)
    for p, ids in trace:
        per[p].append(ids)
    sizes = Counter(n.shape[0] for _, n in trace)
    assert len(per) == 40 and all(n % 40 == 0 for n in sizes.values()), (
        len(per),
        sizes,
    )
    stats = []
    for p, arr in per.items():
        comp = []
        for i in arr:
            lists = i.tolist()
            assert all(len(set(row)) == 8 and max(row) < 256 for row in lists)
            total = sum(len(group) for group in lists)
            used = set().union(*lists)
            same = sum(lists[0][j] == lists[1][j] for j in range(8))
            common = len(set(lists[0]) & set(lists[1]))
            comp.append([total, len(used), common, same])
        stats.append(comp)
    flat = [q for layer in stats for q in layer]
    n, u, pair, same = zip(*flat)
    obj = dict(
        profile=profile,
        variant=variant,
        sha=sha,
        active=len(per),
        sizes=dict(sizes),
        duplicate_fraction=1 - sum(u) / sum(n),
        pair_mean=mean(pair),
        aligned_mean=mean(same),
        hist=dict(Counter(pair)),
    )
    print(json.dumps(obj))
    with Path(".dev/results/d4/reuse.jsonl").open("a") as f:
        print(json.dumps(obj), file=f)
