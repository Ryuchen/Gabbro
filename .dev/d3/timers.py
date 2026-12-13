import time
from functools import wraps
from collections import defaultdict, Counter
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from mlx_vlm.models.qwen4_exp import language as lang

totals = defaultdict(float)
counts = Counter()
observed = set()
cycles = []
active = False


def wrap(obj, name):
    f = getattr(obj, name)

    @wraps(f)
    def measured(*a, **kw):
        if not active:
            return f(*a, **kw)
        t = time.perf_counter()
        v = f(*a, **kw)
        totals[name] += 1000 * (time.perf_counter() - t)
        counts[name] += 1
        if name == "_assemble_small":
            observed.add(
                (
                    a[1].size,
                    tuple((k, vv.shape[1], str(vv.dtype)) for k, vv in v.items())
                    if v is not None
                    else (),
                )
            )
        return v

    setattr(obj, name, measured)


def init():
    global active
    for name in [
        "_chain_next_drafts",
        "_call_backbone_captured",
        "_chain_rollback",
        "_coarse_draft_head",
    ]:
        wrap(bg, name)
    for name in ["_candidate_logits", "hidden"]:
        wrap(bg._CoarseDraftHead, name)
    for name in ["_plan", "gather_host", "_assemble_small"]:
        wrap(lang.DiskBackedShardedEmbedding, name)
    for name in ["_call_host", "_host_ngram_indices", "_host_previous_context"]:
        wrap(lang.Qwen4ExpNGramEmbedding, name)
    orig = bg._run_verify_cycle_chain

    @wraps(orig)
    def measure(*args, **kw):
        global active
        active = True
        totals.clear()
        counts.clear()
        t = time.perf_counter()
        v = orig(*args, **kw)
        elapsed = 1000 * (time.perf_counter() - t)
        active = False
        cycles.append(dict(wall=elapsed, values=dict(totals), counts=dict(counts)))
        return v

    bg._run_verify_cycle_chain = measure
