import json, sys, statistics
from pathlib import Path

for r in map(json.loads, (Path(".dev/results/d3") / (sys.argv[1] + ".jsonl")).open()):
    if not r["trial"] or not r["cycles"]:
        continue
    cs = r["cycles"][1:-1]
    print(
        r["variant"],
        r["gen_tps"],
        len(cs),
        round(statistics.median(c["wall"] for c in cs), 3),
    )
    for name in [
        "_call_backbone_captured",
        "_call_host",
        "_host_ngram_indices",
        "_host_previous_context",
        "gather_host",
        "_plan",
        "_assemble_small",
        "_chain_next_drafts",
        "hidden",
        "_candidate_logits",
        "_chain_rollback",
    ]:
        print(
            name,
            round(statistics.median(c["values"].get(name, 0) for c in cs), 3),
            statistics.median(c["counts"].get(name, 0) for c in cs),
        )
