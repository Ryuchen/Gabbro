import time
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def cycles(native):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._run_verify_cycle_chain
    counts = Counter()
    if native:
        from adaptive import run_cycle

    def step(batch, state, **kw):
        if state.drafts is None:
            return original(batch, state, **kw)
        k = state.drafts.size
        label = "copy" if state.copy_drafts else str(k)
        cpu = time.thread_time_ns()
        wall = time.perf_counter_ns()
        if native:
            value = run_cycle(batch, state, original, counts, kw)
        else:
            value = original(batch, state, **kw)
        counts["wall_ns"] += time.perf_counter_ns() - wall
        counts["cpu_ns"] += time.thread_time_ns() - cpu
        counts[label] += 1
        counts["cycles"] += 1
        counts["emitted"] += len(state.queue)
        return value

    with patch.object(bg, "_run_verify_cycle_chain", step):
        yield counts
