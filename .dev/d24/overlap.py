from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mlx.core as mx
from measure23 import now


@contextmanager
def observe_ple(lang, layer, mode, cache=None):
    tab = layer.ple.ple_embedding.ngram_embedding
    cls = type(tab)
    ple = type(layer.ple)
    orig = cls._assemble
    call = ple.__call__
    gather = cls.gather_host
    read = lang._ple_run_row_reads
    rows = []
    current = None

    def record(*event):
        rows.append(event)

    def assemble(self, host, plan):
        if self is not tab or host.size < 1024:
            return orig(self, host, plan)
        t = now()
        if cache is None:
            y = orig(self, host, plan)
        else:
            y = cache.fetch(self, host, plan, orig)
        record(
            "assemble", t, now(), int(host.size), sum(buf.nbytes for buf in y.values())
        )
        return y

    def before(self, x, *args, **kwargs):
        nonlocal current
        if self is not layer.ple or x.shape[1] < 1024:
            return call(self, x, *args, **kwargs)
        current = x
        try:
            if mode in ("base", "async"):
                t = now()
                if mode == "async":
                    mx.async_eval(x)
                record("submit", t, now(), int(x.shape[1]))
            return call(self, x, *args, **kwargs)
        finally:
            current = None

    def collect(self, host, shape):
        if self is not tab or host.size < 1024:
            return gather(self, host, shape)
        if mode in ("pending", "hot") and current is not None:
            with self._prefetch_lock:
                pending = self._pending.get(host.tobytes())
                waiting = pending is not None and not pending[1].done()
            t = now()
            if waiting:
                mx.async_eval(current)
            record("submit", t, now(), int(current.shape[1]), waiting)
        t = now()
        y = gather(self, host, shape)
        record("gather", t, now(), int(host.size), bool(self.last_prefetch_hit))
        return y

    def reads(group):
        start = now()
        read(group)
        record("io", start, now(), len(group), sum(g[4] for g in group))

    with ExitStack() as stack:
        for obj, key, fn in (
            (cls, "_assemble", assemble),
            (cls, "gather_host", collect),
            (ple, "__call__", before),
            (lang, "_ple_run_row_reads", reads),
        ):
            stack.enter_context(patch.object(obj, key, fn))
        yield rows
