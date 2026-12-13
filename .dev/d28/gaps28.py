"""Partition the post-first-token window on the mach clock."""

from math import isclose


def gaps(r):
    start, end = r["first"], r["end"]
    calls = r["submit"]
    times = r["gpu"]
    assert len(calls) == len(times) and times == sorted(times)
    # A later-starting buffer may already be queued on another stream.
    future = [end] * (len(calls) + 1)
    for i in range(len(calls) - 1, -1, -1):
        future[i] = min(future[i + 1], calls[i][0])
    cursor = start
    spans = r["spans"]
    assert all(prev[1] <= nxt[0] for prev, nxt in zip(spans, spans[1:]))
    before = after = inside = 0
    buffers = with_names = idx = 0
    for i, (a, b) in enumerate(times):
        if a >= end:
            break
        if b <= start:
            continue
        buffers += 1
        with_names += int(calls[i][1] > 0)
        if a > cursor:
            pivot = min(a, max(cursor, future[i]))
            before += pivot - cursor
            after += a - pivot
            while idx < len(spans) and spans[idx][1] <= cursor:
                idx += 1
            j = idx
            while j < len(spans) and spans[j][0] < a:
                inside += max(0, min(a, spans[j][1]) - max(cursor, spans[j][0]))
                j += 1
        cursor = max(b, cursor)
    tail = max(0, end - cursor)
    total = (before + after + tail) * 1000
    m = r["metrics"]
    assert isclose(
        total, 1000 * (end - start) - m["gpu_ms"] + m["gpu_prefill_ms"], abs_tol=0.01
    )
    return dict(
        buffers=buffers,
        named_buffers=with_names,
        uncovered_ms=total,
        before_commit_ms=1000 * before,
        queued_ms=1000 * after,
        tail_ms=1000 * tail,
        verify_gap_ms=1000 * inside,
        cycles=len(spans),
    )
