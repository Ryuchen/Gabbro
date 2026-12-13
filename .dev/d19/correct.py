import asyncio
import sys
from unittest.mock import patch

import mlx.core as mx
from cases import digest, qa, questions
from common import OUT, load, save
from engine import Adaptive, Trace, _run_single_test, first, ids, session

from omlx.custom_kernels.quant_matmul import ane
from omlx.patches import qwen35_q4_mlp as mlp


class ColdAdaptive(Adaptive):
    def reset(self):
        super().reset()
        if not self.ready:
            self.layers.select("plain")


class Repair:
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, g, x, verify):
        if verify or x.shape[1] < 2048:
            return None
        cfg = g._omlx_ane_gdn_config
        s = g._omlx_ane_gdn_state
        qkv = g.in_proj_qkv
        n = cfg.sequence_length
        cuts = s.cpu_outputs
        assert n == 2048 and cuts == 1024
        blocks = []
        for i in range(0, x.shape[1] - n + 1, n):
            a = mx.contiguous(x[:, i : i + n])
            if self.mode == "slice":
                combined = ane.ane_cpu_fp16_affine_qmm_t(
                    a,
                    s.cpu_weight,
                    s.weight,
                    s.scales,
                    s.biases,
                    s.model,
                    s.bits,
                    cfg.variant,
                    s.group_size,
                    1,
                    4,
                    True,
                )
                tail = combined[..., s.z_outputs + cuts :]
                cpu = mx.quantized_matmul(
                    a,
                    qkv.weight[:cuts],
                    qkv.scales[:cuts],
                    qkv.biases[:cuts],
                    group_size=s.group_size,
                    bits=s.bits,
                )
                q = mx.concatenate([cpu, tail], axis=-1)
            else:
                q = qkv(a)
            blocks.append((q, g.in_proj_z(a)))
        tail = x[:, len(blocks) * n :]
        if tail.shape[1]:
            blocks.append((qkv(tail), g.in_proj_z(tail)))
        q, z = (mx.concatenate(seq, axis=1) for seq in zip(*blocks, strict=True))
        self.count += 1
        if self.audit:
            refs = (qkv(x), g.in_proj_z(x))
            self.check.append(
                mx.stack(
                    [
                        mx.array_equal(m.view(mx.uint8), r.view(mx.uint8))
                        for m, r in zip((q, z), refs, strict=True)
                    ]
                ).tolist()
            )
        return q, z, *g._project_gates(x)

    def start(self, audit=False):
        self.count = 0
        self.check = []
        self.audit = audit


async def run(mode):
    base = {r["case"]: r for r in load("stock")}
    async with session() as (e, native):
        repair = Repair("slice" if mode == "final" else mode)
        depth = "auto" if mode in ("final", "tiled") else "one"
        with (
            patch.object(mlp, "_LM_GDN_PREFILL_BACKEND", repair),
            (OUT / (mode + ".jsonl")).open("x") as f,
        ):

            def emit(name, r):
                assert repair.count == 30
                pos = first(base[name]["ids"], r["ids"])
                checks = (
                    [sum(r) for r in zip(*repair.check, strict=True)]
                    if repair.check
                    else []
                )
                print(
                    mode,
                    name,
                    pos,
                    checks,
                    r.get("ttft_ms"),
                    r.get("gen_tps"),
                    r.get("ops"),
                )
                save(
                    f,
                    dict(
                        **r,
                        case=name,
                        first=pos,
                        aligned=checks,
                        depths=dict(native.depths),
                    ),
                )

            for name, m in (await questions()).items():
                repair.start(True)
                native.select(e, depth)
                emit(name, await qa(e, m))
            for j in (1, 2, 3):
                for profile in ("code_python", "novel_en"):
                    name = profile + str(j)
                    native.select(e, depth)
                    repair.start()
                    p = ids(e, 4096, profile, j)
                    assert digest(p) == base[name]["prompt"]
                    t = Trace(e)
                    r = await _run_single_test(t, p, 128, len(p))
                    assert not r["cached_tokens"] and len(t.ids) == 128
                    ops = ane.ane_profile_snapshot()["gdn"]["operations"]
                    assert ops == (30 if repair.mode == "slice" else 0)
                    emit(name, dict(**r, ids=t.ids, ops=ops))


if __name__ == "__main__":
    with patch("engine.Adaptive", ColdAdaptive):
        asyncio.run(run(sys.argv[1]))
