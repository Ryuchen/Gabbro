from copy import copy
import mlx.core as mx
import _d8
from omlx.patches.mlx_lm_mtp import batch_generator as bg


class Backend:
    def __init__(self, b, s):
        self.b, self.s = b, s
        self.matcher = copy(b._matchers[0])
        self.coarse = bg._coarse_draft_head(b.model)
        if not (
            bg._is_greedy(b)
            and bg._proc_list(b) is None
            and self.coarse is not None
            and s.chain
            and s.depth == 1
            and s.controller is None
            and not s.head_clone
            and not s.copy_drafts
            and not bg._tokens_to_commit_boundary(b)
            and bg._cluster_mtp(b.model) is None
            and bg._drafter_for(b.model) is None
            and bg._drafts_before_commit(b.model)
            and len(b.uids) == 1
        ):
            raise ValueError(
                "Expected singleton greedy Qwen4 Lightning with fixed depth 1"
            )

    def forward(self, ids):
        return bg._call_backbone(self.b.model, ids, self.b.prompt_cache, n_confirmed=1)

    def stop(self, t):
        return bool(self.matcher.advance(t))

    def head(self, hidden, tokens, ids, was_copy, accepted, k):
        s, b = self.s, self.b
        if was_copy:
            s.context_copy.observe(accepted, k)
        copied = bg._context_copy_drafts(b, s, ids)
        bg._mtp_head_trim_to(s.mtp_cache, s.hist_offset)
        source, _ = self.coarse.hidden(
            bg._head_input(b.model, hidden), tokens, s.mtp_cache
        )
        s.hist_offset += len(ids)
        if copied:
            return (mx.array(copied, dtype=mx.uint32),)
        return self.coarse._candidate_logits(source)

    def commit(self, rollback, accepted, k):
        if not bg._chain_rollback(
            self.b.model, self.b.prompt_cache, accepted, k, rollback
        ):
            raise RuntimeError("Model rejected speculative rollback")


class Controller:
    def __init__(self):
        self.loop = None
        self.starts = 0

    def close(self):
        if self.loop is not None:
            self.loop.close()
            self.loop = None

    def run(self, b, s):
        if self.loop is None:
            self.starts += 1
            self.loop = _d8.decode(
                Backend(b, s), s.next_main, s.drafts, b.max_tokens[0] - b._num_tokens[0]
            )
        out, s.next_main, s.drafts, was_copy, s.copy_drafts, done, k = next(self.loop)
        if done:
            self.close()
        accepted = len(out) - 1
        stats = s.stats
        stats.cycles += 1
        if was_copy:
            stats.copy_cycles += 1
            stats.copy_drafted += k
            stats.copy_accepted += accepted
        else:
            if not stats.depth_drafted:
                stats.depth_drafted = [0]
                stats.depth_accepted = [0]
            stats.depth_drafted[0] += 1
            stats.depth_accepted[0] += accepted
            stats.accepts += accepted
        stats.rejects += int(accepted < k)
        s.queue.extend(out)
