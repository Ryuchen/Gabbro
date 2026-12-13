"""Partial vocabulary for greedy MTP proposals only. The target verifier stays unchanged."""

from contextlib import contextmanager
from contextvars import ContextVar
from unittest.mock import patch

import mlx.core as mx

from omlx.patches.mlx_lm_mtp import batch_generator as bg

active = ContextVar("d30_active", default=None)
sizes = {"p8": 8192, "h8": 8192, "h32": 32768, "h64": 65536}


def supported(head, h):
    return (
        h.ndim == 3
        and h.shape[0] == 1
        and h.shape[-1] == 2048
        and h.dtype == mx.float16
        and getattr(head, "bits", None) == 6
        and head.group_size == 64
        and getattr(head, "mode", "affine") == "affine"
        and head.weight.shape == (248320, 384)
        and head.scales.shape == (248320, 32)
        and head.scales.dtype == mx.float16
        and not hasattr(head, "quantized_rows")
    )


def extra_ids(history, n):
    # Bound request-local storage. Prefer recent unique IDs, then sort to preserve tie order.
    seen = {}
    for token in reversed(history[-8192:]):
        if not isinstance(token, int):
            continue
        if n <= token < 248320:
            seen[token] = None
            if len(seen) == 1024:
                break
    return sorted(seen)


class Slice:
    def __init__(self, head, mode, history):
        n = sizes[mode]
        self.n = n
        self.prefix = tuple(x[:n] for x in (head.weight, head.scales, head.biases))
        extra = extra_ids(history, n) if mode.startswith("h") else []
        self.count = len(extra)
        self.extra = None
        if extra:
            extra += [extra[-1]] * (-len(extra) % 8)
            self.ids = mx.array(extra, dtype=mx.uint32)
            self.extra = bg._head_rows(head, self.ids)

    @staticmethod
    def score(x, w):
        return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=6)

    def predict(self, h):
        x = h[:, -1, :]
        y = self.score(x, self.prefix)
        if self.extra is None:
            return mx.argmax(y, axis=-1)
        z = self.score(x, self.extra)
        i = mx.argmax(mx.concatenate((y, z), axis=-1), axis=-1)
        offset = mx.maximum(i, self.n) - self.n
        return mx.where(i < self.n, i, mx.take(self.ids, offset))


def confident(state):
    s = state.stats
    return (
        state.depth == 3
        and s.rejects == 0
        and len(s.depth_accepted) >= 3
        and s.depth_accepted[2] >= 2
    )


@contextmanager
def install_head(mode):
    conditional = mode in ("guard", "both")
    if conditional:
        mode = "h64"
    stats = dict(calls=0, fallback=0, extra=0, prefix=sizes.get(mode, 0))
    if mode == "base":
        yield stats
        return
    assert mode in sizes and mx.device_info()["device_name"] == "Apple M1 Max"
    raw = bg._chain_next_drafts
    greedy = bg._CoarseDraftHead.greedy_token

    def chain(gen_batch, state, *args, **kw):
        tok = active.set((state, gen_batch))
        try:
            return raw(gen_batch, state, *args, **kw)
        finally:
            active.reset(tok)

    def predict(self, h):
        head = self.lang.lm_head
        scope = active.get()
        if scope is None or not supported(head, h):
            stats["fallback"] += 1
            return greedy(self, h)
        state, batch = scope
        if conditional and not confident(state):
            stats["fallback"] += 1
            return greedy(self, h)
        subset = getattr(state, "_d30_slice", None)
        if subset is None:
            subset = Slice(head, mode, batch.tokens[0])
            state._d30_slice = subset
        stats["calls"] += 1
        stats["extra"] = subset.count
        return subset.predict(h)

    with (
        patch.object(bg, "_chain_next_drafts", chain),
        patch.object(bg._CoarseDraftHead, "greedy_token", predict),
    ):
        yield stats


async def trials(tag, sample):
    if tag == "head":
        for i, p in enumerate(("code_python", "novel_en")):
            await sample("h8", p, 1, 512, True)
            modes = ["base", "p8", "h8", "h32", "h64"]
            for j in (1, 2):
                for m in modes if (i + j) % 2 else modes[::-1]:
                    await sample(m, p, j, 512)
        return
    if tag == "verify":
        cases = [
            (p, j) for j in (4, 5, 6, 7) for p in ("code_python", "code_mixed")
        ] + [("novel_en", j) for j in (1, 2, 3)]
        for i, (p, j) in enumerate(cases):
            if i in (0, 8):
                await sample("both", p, j, 512, True)
            order = ["base", "guard", "both"]
            order = order[i % 3 :] + order[: i % 3]
            if i % 2:
                order.reverse()
            for m in order:
                await sample(m, p, j, 512)
        return
    if tag == "long":
        for i, (p, j) in enumerate([("novel_en", 2), ("code_python", 1)]):
            await sample("both", p, j, 8192, True)
            for m in (
                ["base", "both", "both", "base"]
                if not i
                else ["both", "base", "base", "both"]
            ):
                await sample(m, p, j, 8192)
        return
    raise ValueError(tag)
