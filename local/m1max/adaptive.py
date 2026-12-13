"""Single-request Decode coroutine for the local Qwen4 profile."""

import time
from copy import copy
from unittest.mock import patch

import _d8
import mlx.core as mx
from layers import Layers

from omlx.patches.mlx_lm_mtp import batch_generator as bg


class Backend:
    def __init__(self, batch, counts):
        self.layers = Layers(None, adapter=batch.model, widths=(2, 3, 4))
        self.layers.mode = "graph"
        self.ready = set()
        self.counts = counts

    def forward(self, ids):
        b = self.batch
        rows = ids.shape[1]
        # Metal first-use checks evaluate and detach the graph for a new width.
        if rows in self.ready:
            with patch.object(self.layers.typ, "__call__", self.layers.wrapper):
                return bg._call_backbone(b.model, ids, b.prompt_cache, n_confirmed=1)
        self.ready.add(rows)
        return bg._call_backbone(b.model, ids, b.prompt_cache, n_confirmed=1)

    def verified(self):
        self.sample_start = time.perf_counter()
        self.state.stats.backbone_ms += (self.sample_start - self.start) * 1000

    def stop(self, token):
        return bool(self.matcher.advance(token))

    def record(self, copied, accepted, k):
        state = self.state
        stats = state.stats
        stats.cycles += 1
        stats.zero_cycles += int(k == 0)
        if copied:
            stats.copy_cycles += 1
            stats.copy_drafted += k
            stats.copy_accepted += accepted
            state.context_copy.observe(accepted, k)
        else:
            pad = max(k, state.depth) - len(stats.depth_drafted)
            stats.depth_drafted.extend([0] * pad)
            stats.depth_accepted.extend([0] * pad)
            for i in range(min(k, accepted + 1)):
                stats.depth_drafted[i] += 1
                stats.depth_accepted[i] += int(i < accepted)
            stats.accepts += accepted
        stats.rejects += int(accepted < k)
        stats.sample_ms += (time.perf_counter() - self.sample_start) * 1000
        bg.live_rows.settle(None)

    def head(self, hidden, tokens, ids, was_copy, accepted, k):
        start = time.perf_counter()
        s, b = self.state, self.batch
        if not s.head_clone:
            bg._mtp_head_trim_to(s.mtp_cache, s.hist_offset)
        s.copy_drafts = False
        copied = bg._context_copy_drafts(b, s, ids)
        bg._chain_next_drafts(
            b, s, hidden, tokens.reshape(-1), None, depth=0 if copied else None
        )
        if copied:
            s.drafts = mx.array(copied, dtype=mx.uint32)
            s.draft_lps = []
            s.draft_accept_lps = []
            s.copy_drafts = True
        s.stats.mtp_head_ms += (time.perf_counter() - start) * 1000
        return s.drafts, s.copy_drafts

    def commit(self, rollback, accepted, k):
        b = self.batch
        start = time.perf_counter()
        if accepted == k and rollback is None:
            bg._clear_rollback(b.prompt_cache)
        elif not bg._chain_rollback(b.model, b.prompt_cache, accepted, k, rollback):
            raise bg._MtpStepFallback("cache layer rejects chain rollback")
        self.state.stats.cache_ops_ms += (time.perf_counter() - start) * 1000

    def step(self, batch, state, loop):
        self.batch, self.state = batch, state
        self.matcher = copy(batch._matchers[0])
        self.start = time.perf_counter()
        try:
            out, state.next_main, state.drafts, was_copy, state.copy_drafts, done, k = (
                next(loop)
            )
        finally:
            self.batch = self.state = self.matcher = None
        state.queue.extend(out)
        untimed = state.copy_untimed or state.draft_untimed
        state.copy_untimed = state.draft_untimed = False
        ctrl = state.controller
        if ctrl is not None and not was_copy:
            warm = bool(ctrl._warmup)
            keepalive = bool(getattr(state.mtp_cache, "fold_keepalive", False))
            if keepalive:
                state.mtp_cache.fold_keepalive = False
            ctrl.observe(
                k,
                len(out) - 1,
                (time.perf_counter() - self.start) * 1000,
                time_sample=not keepalive and not untimed,
            )
            bg._maybe_finish_mtp_reentry_probe(batch, state, was_warmup=warm)
        self.counts["native"] += 1
        self.counts["reused"] += self.layers.count.pop("reused", 0)
        self.counts["segments"] += self.layers.count.pop("segments", 0)
        return done


def run_cycle(batch, state, original, counts, kwargs):
    session = getattr(state, "_d33_session", None)
    distance = bg._tokens_to_commit_boundary(batch)
    boundary = state.drafts is not None and 0 < distance <= state.drafts.size + 1
    if (
        kwargs
        or len(batch.uids) != 1
        or not bg._is_greedy(batch)
        or bg._proc_list(batch) is not None
        or not state.chain
        or state.depth_sizer is not None
        or boundary
        or state.drafts is None
        or state.next_main is None
        or state.drafts.size > 15
        or bg._cluster_mtp(batch.model) is not None
        or bg._drafter_for(batch.model) is not None
        or not bg._drafts_before_commit(batch.model)
        or callable(getattr(batch.model, "mtp_clamp_accept", None))
        or getattr(state.controller, "observe_before_draft", False)
        or (session is None and state.copy_drafts)
    ):
        if session is not None:
            session[1].close()
            state._d33_session = None
        if boundary:
            state._d33_boundary = True
            counts["boundary"] += 1
        counts["fallback"] += 1
        return original(batch, state, **kwargs)
    if session is None:
        backend = Backend(batch, counts)
        loop = _d8.adaptive(
            backend,
            state.next_main,
            state.drafts,
            batch.max_tokens[0] - batch._num_tokens[0],
        )
        state._d33_session = (backend, loop)
        counts["starts"] += 1
        if getattr(state, "_d33_boundary", False):
            state._d33_boundary = False
            counts["resumed"] += 1
    else:
        backend, loop = session
    done = True
    try:
        done = backend.step(batch, state, loop)
    finally:
        if done:
            loop.close()
            state._d33_session = None
            backend.layers.plans.clear()
