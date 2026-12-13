import mlx.core as mx
from collections import Counter

choice = None
counts = Counter()


def prepare():
    pass


def switch(e, routing):
    global choice
    if choice is None:
        from mlx_vlm.models.qwen4_exp import language as lang

        original = lang.Qwen4ExpMTPModule.fuse_inputs
        oldple = lang.Qwen4ExpNGramEmbedding._call_host

        def early(self, *a, **kw):
            out = original(self, *a, **kw)
            if out.shape[1] <= 4:
                counts["draft"] += 1
                if choice in ("draft", "both"):
                    mx.async_eval(out)
            return out

        def ple(self, *a, **kw):
            out = oldple(self, *a, **kw)
            if out.shape[1] <= 4:
                counts["ple"] += 1
                if choice in ("ple", "both"):
                    mx.async_eval(out)
            return out

        lang.Qwen4ExpMTPModule.fuse_inputs = early
        lang.Qwen4ExpNGramEmbedding._call_host = ple
    counts.clear()
    choice = routing


def audit(e, v):
    print(v, dict(counts))
    assert counts["draft"] and counts["ple"]
