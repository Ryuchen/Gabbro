from pathlib import Path
import json
from statistics import median
from collections import defaultdict

D = Path(__file__).resolve().parent
result_dir = D / "results/tune"
paths = sorted(result_dir.glob("*.jsonl"))
groups = defaultdict(list)
hashes = {}
total = 0
for f in paths:
    for r in map(json.loads, f.read_text().splitlines()):
        n = r["prompt_tokens"]
        total += 1
        assert (
            r["completion_tokens"] == 64 and r["cached_tokens"] == 0 and r["mtp_active"]
        )
        assert sum(r["actual_chunks"]) == n - 1
        assert all(
            c <= step
            for c, step in zip(r["actual_chunks"], r["requested_steps"], strict=True)
        )
        corpus = r.get("corpus", "code_python")
        assert hashes.setdefault((corpus, n), r["prompt_hash"]) == r["prompt_hash"]
        if r["warmup"]:
            continue
        name = r.get("tag", "scan")
        choice = r["mtp_fixed"] if name == "mtp" else r["step"]
        groups[name, corpus, n, choice].append(r)
print("# M1 Max · Qwen4-35B-A3B-oQ3e-mtp 试验记录\n")
print(
    f"oMLX 5872dbca35ec，MLX 0.32.5，单请求，FP16 激活，MTP，PLE 默认 mmap。{total} 次请求，去掉预热保留 {sum(map(len, groups.values()))} 次。每次输出 64 tokens，温度 0，输入按语料及长度校验哈希，前缀缓存命中均为 0。"
)
print(
    "直接调用 VLMBatchedEngine，时间不含模型载入、分词和 HTTP 传输。吞吐和首 token 时间为中位数，内存取 MLX 峰值最大值。各阶段先后运行，热状态和系统负载可能影响结果。"
)
print(
    "\nscan 是原版两种分块的初筛。mmap 和 resident 在原版 4096 步长下只切换 PLE。mtp 用原版分别测试 Python 和英文小说，0 代表自适应。kernels 只改 MoE 与稀疏注意力，final 再启用自动分块。stock 表示由调度器选取。输出列记录生成文本的 SHA-256 前 8 位。\n"
)
print(
    "| 阶段 | 语料 | 输入 | 步长或深度 | 轮次 | 实际块 | PP tok/s | TTFT 秒 | TG tok/s | GiB | 输出 |"
)
print("|---|---|---:|---|---:|---|---:|---:|---:|---:|---|")
for (tag, corpus, n, opt), rows in sorted(groups.items()):
    m = lambda k: median(r[k] for r in rows)
    ids = ",".join(sorted({r.get("response_hash", "—")[:8] for r in rows}))
    chunks = "+".join(map(str, rows[0]["actual_chunks"]))
    assert all(r["actual_chunks"] == rows[0]["actual_chunks"] for r in rows)
    print(
        f"| {tag} | {corpus} | {n} | {opt} | {len(rows)} | {chunks} | {m('processing_tps'):.1f} | {m('ttft_ms') / 1000:.3f} | {m('gen_tps'):.1f} | {max(r['peak_memory_bytes'] for r in rows) / 2**30:.2f} | {ids} |"
    )
print("\n## 原始记录\n")
for f in paths:
    print(f"- `{f.name}`")
