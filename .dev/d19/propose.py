import asyncio
import sys
import time
from unittest.mock import patch

import mlx.core as mx
from common import OUT, save, sweep
from engine import session, speed

from omlx.custom_kernels.quant_matmul import ane
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.utils.sampling import top_k_indices


class Proposal:
    def __init__(self, lm, n):
        self.calls = 0
        self.original = bg._CoarseDraftHead._candidate_logits
        head = lm.lm_head
        self.n = n
        begin = time.perf_counter()
        w = mx.contiguous(
            mx.dequantize(
                *bg._head_rows(head, mx.arange(n)),
                group_size=head.group_size,
                bits=head.bits,
            ).astype(mx.float32)
        )
        mx.eval(w)
        self.model = ane.ane_compile_linear(w, 32)
        self.build = time.perf_counter() - begin
        print("compiled", w.shape, self.build)

    def candidates(self, head, h):
        row = h[:, -1, :]
        assert row.shape == (1, 2048) and row.dtype == mx.float16
        self.calls += 1
        planar = mx.contiguous(mx.pad(row, [(0, 31), (0, 0)]).T)
        y = ane._ext.ane_planar(planar, self.model)
        scores = y[:, 0].reshape(1, -1).astype(mx.float32)
        picks = top_k_indices(scores, bg._COARSE_CANDIDATES)
        lm = head.lang.lm_head
        logits = mx.quantized_matmul(
            row,
            *bg._head_rows(lm, picks.reshape(-1)),
            transpose=True,
            group_size=lm.group_size,
            bits=lm.bits,
        )
        return picks, logits.astype(mx.float32)

    async def run(self, e, native, p, mode, budget):
        self.calls = 0

        def choose(head, h):
            return self.candidates(head, h)

        fn = choose if mode == "ane" else self.original
        record = {}
        original = bg._run_verify_cycle_chain

        def cycle(b, s, **kw):
            original(b, s, **kw)
            record.update(
                accept=s.stats.accepts,
                cycles=s.stats.cycles,
                copies=s.stats.copy_cycles,
            )

        with (
            patch.object(bg._CoarseDraftHead, "_candidate_logits", fn),
            patch.object(bg, "_run_verify_cycle_chain", cycle),
        ):
            r = await speed(e, native, p, "one", budget)
        profile = ane.ane_profile_snapshot()["mlp"]
        assert not self.model.has_error()
        assert (
            bool(self.calls) == (mode == "ane") and self.calls == profile["operations"]
        )
        return dict(
            **r,
            **record,
            ops=self.calls,
            ane_ms=profile["ane0_eval_ns"] / 1e6,
            n=self.n,
            compile_s=self.build,
        )


async def main(n):
    async with session() as (e, native):
        draft = await asyncio.get_running_loop().run_in_executor(
            e._engine._mlx_executor, Proposal, e._adapter._language_model, n
        )
        with (OUT / f"proposal{n}.jsonl").open("x") as f:
            async for r in sweep(e, native, draft.run, ["gpu", "ane"]):
                print(
                    r["trial"],
                    r["variant"],
                    r["profile"],
                    r["gen_tps"],
                    r["ops"],
                    r["accept"],
                    r["cycles"],
                    r.get("first"),
                )
                save(f, r)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
