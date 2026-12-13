"""Summarize local data, keeping warmup requests out of throughput statistics."""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from quality import tasks

answers = {name: answer for name, _, answer in tasks()}


def content_correct(row):
    text = row["text"]
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    try:
        obj = json.loads(text)
    except ValueError:
        return False
    if row["name"] == "squares" and isinstance(obj, dict) and set(obj) == {"squares"}:
        obj = obj["squares"]
    return obj == answers[row["name"]]


root = Path(__file__).parent / "results" / "decode"


def summarize(tag):
    data = root / (tag + ".jsonl")
    groups = defaultdict(list)
    hashes = {}
    if data.is_file():
        for line in data.read_text().splitlines():
            item = json.loads(line)
            if (
                item["trial"]
                and hashes.setdefault(item["prompt_hash"], item["profile"])
                == item["profile"]
            ):
                groups[item["profile"], item["variant"]].append(item)
        for key, rows in groups.items():
            assert len({r["prompt_hash"] for r in rows}) == 1
            print(
                *key,
                "n",
                len(rows),
                "tg",
                round(statistics.median(r["gen_tps"] for r in rows), 2),
                "ttft",
                round(statistics.median(r["ttft_ms"] for r in rows), 1),
                "hash",
                dict(Counter(r["sha"][:7] for r in rows)),
                "raw",
                [r["gen_tps"] for r in rows],
            )
    qa = root / (tag + "-quality.jsonl")
    if not qa.is_file():
        return
    quality = defaultdict(list)
    for line in qa.read_text().splitlines():
        item = json.loads(line)
        assert not item["cache"]
        quality[item["v"]].append(item)
    for k, rows in quality.items():
        print(
            k,
            "ok",
            sum(r["ok"] for r in rows),
            "/",
            len(rows),
            "content",
            sum(content_correct(r) for r in rows),
            "of",
            len(rows),
            "failures",
            [r["name"] for r in rows if not r["ok"]],
        )
        measured = [r for r in rows if r["trial"]]
        if measured:
            print(
                "  total time",
                round(sum(r["seconds"] for r in measured), 3),
                "TG",
                round(
                    sum(r["n"] - 1 for r in measured)
                    / sum(r["seconds"] - r["ttft"] for r in measured),
                    1,
                ),
            )
        for r in rows:
            if r["trial"]:
                print(
                    r["name"],
                    r["n"],
                    round(r["tg"], 2),
                    round(r["ttft"] * 1000),
                    round(r["seconds"], 3),
                    r["ok"],
                )


for tag in sys.argv[1:]:
    summarize(tag)
