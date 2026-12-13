import asyncio
import json
from unittest.mock import patch

import mlx.core as mx
from cases import digest, qa, questions
from core import OUT
from engine import Trace, _run_single_test, first, ids, session

from omlx.custom_kernels.quant_matmul import ane
from omlx.patches import qwen35_q4_mlp as mlp


def z_only(g, x, verify):
    if verify or x.shape[1] < 2048:
        return None
    s = g._omlx_ane_gdn_state
    cfg = g._omlx_ane_gdn_config
    w = g.in_proj_qkv
    size = cfg.sequence_length
    blocks = []
    for i in range(0, x.shape[1] - size + 1, size):
        a = mx.contiguous(x[:, i : i + size])
        out = ane.ane_affine_qmm_t(
            a, w.weight, w.scales, w.biases, s.model, s.bits, cfg.variant, s.group_size
        )
        blocks.append((out[..., s.z_outputs :], out[..., : s.z_outputs]))
    tail = x[:, len(blocks) * size :]
    if tail.shape[1]:
        blocks.append((w(tail), g.in_proj_z(tail)))
    q, z = (mx.concatenate(seq, axis=1) for seq in zip(*blocks, strict=True))
    return q, z, *g._project_gates(x)


async def main():
    before = {
        r["case"]: r
        for r in map(json.loads, (OUT / "stock.jsonl").read_text().splitlines())
    }
    async with session() as (e, native):
        with (
            patch.object(mlp, "_LM_GDN_PREFILL_BACKEND", z_only),
            (OUT / "gate.jsonl").open("x") as f,
        ):

            def save(case, r):
                pos = first(before[case]["ids"], r["ids"])
                print(case, pos, r.get("ttft_ms"), r["ids"][:3])
                print(json.dumps(dict(**r, case=case, first=pos)), file=f, flush=True)

            for name, m in (await questions()).items():
                native.select(e, "one")
                save(name, await qa(e, m))
            for j in (1, 2, 3):
                for profile in ("code_python", "novel_en"):
                    name = profile + str(j)
                    native.select(e, "one")
                    p = ids(e, 4096, profile, j)
                    assert digest(p) == before[name]["prompt"]
                    t = Trace(e)
                    r = await _run_single_test(t, p, 128, len(p))
                    assert not r["cached_tokens"] and len(t.ids) == 128
                    ops = ane.ane_profile_snapshot()["gdn"]["operations"]
                    assert ops == 30, ops
                    save(name, dict(**r, ids=t.ids, ops=ops))


if __name__ == "__main__":
    asyncio.run(main())
