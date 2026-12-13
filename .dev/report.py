"""Summarize one or more compatible prefill logs in Markdown."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import json
import sys

groups = defaultdict(list)
prompts = {}
cases = set()
total = 0
for filename in sys.argv[1:]:
    for line in Path(filename).read_text().splitlines():
        r = json.loads(line)
        total += 1
        cases.add(
            tuple(
                r[k] for k in ("revision", "model", "ple", "chip", "completion_tokens")
            )
        )
        n = r["prompt_tokens"]
        assert prompts.setdefault(n, r["prompt_hash"]) == r["prompt_hash"]
        assert (
            not r["cached_tokens"] and not r["smoke"] and r["completion_tokens"] == 64
        )
        step = r["step"]
        actual = 4096 if step == "stock" else step
        assert set(r["requested_steps"]) == {actual}
        expected = [min(actual, n - 1 - i) for i in range(0, n - 1, actual)]
        assert expected == r["actual_chunks"], r
        if not r["warmup"]:
            groups[n, step].append(r)
assert len(cases) == 1
rev, model, ple, chip, tokens = cases.pop()
print(f"# {chip} · {Path(model).name}\n")
print(
    f"oMLX `{rev[:12]}`，PLE {ple}，单请求，固定 Python 代码输入，输出 {tokens} tokens，温度 0。"
)
print(
    f"共 {total} 次请求，排除预热后保留 {sum(map(len, groups.values()))} 次。相同长度的输入哈希一致，缓存命中均为零，实际分块均核对通过。"
)
print(
    "首 token 延迟和吞吐取中位数，内存取 MLX 峰值的最大值，不含整个系统占用。相对变化以同一轮强制 4096 为基准。\n"
)
print(
    "| 输入 | 分块 | 次数 | Prefill tok/s | 相对变化 | Prefill 范围 | 首 token 秒 | 生成 tok/s | MLX GiB |"
)
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for (n, step), rs in sorted(
    groups.items(), key=lambda kv: (kv[0][0], 0 if kv[0][1] == "stock" else kv[0][1])
):
    pp = [r["processing_tps"] for r in rs]
    base = groups.get((n, 4096))
    delta = (
        f"{100 * (median(pp) / median(r['processing_tps'] for r in base) - 1):+.1f}%"
        if base
        else "—"
    )
    print(
        f"| {n} | {'默认' if step == 'stock' else step} | {len(rs)} | {median(pp):.1f} | {delta} | {min(pp):.1f}–{max(pp):.1f} | {median(r['ttft_ms'] for r in rs) / 1000:.3f} | {median(r['gen_tps'] for r in rs):.1f} | {max(r['peak_memory_bytes'] for r in rs) / 2**30:.2f} |"
    )
print(
    "\n默认行使用独立加载的原始调度器。输入的最后一个 token 进入生成阶段，4096 输入下 4096 和 8192 的实际分块相同。\n"
)
print("原始数据见 " + "、".join(f"`{Path(f).name}`" for f in sys.argv[1:]) + "。")
