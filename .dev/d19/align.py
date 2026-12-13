import ast
import asyncio
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from common import OUT, save, sweep
from engine import session, speed

from omlx.patches import qwen35_gdn_verify_fused as gdn


def align(mode="both"):
    if mode == "native":
        return nullcontext()
    tree = ast.parse(
        (Path(__file__).parent / "before/qwen35_gdn_verify_fused.py").read_text()
    )
    text = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_HELPERS"
    )
    rules = {
        "exp": ("gdn_h(metal::precise::exp(static_cast<float>(d)))", "metal::exp(d)"),
        "log": (
            "metal::precise::divide(metal::precise::log(xp1), xp1 - 1.0f)",
            "(metal::log(xp1) / (xp1 - 1.0f))",
        ),
    }
    for name, (s, r) in rules.items():
        if mode in (name, "both"):
            assert text.count(s) == 1
            text = text.replace(s, r)
    return patch.object(gdn, "_HELPERS", text)


async def main(name):
    with align(name), (OUT / (name + ".jsonl")).open("x") as f:
        async with session() as (e, native):
            async for r in sweep(e, native, speed, ["one", "two", "auto"]):
                print(
                    r["trial"],
                    r["profile"],
                    r["mode"],
                    r["gen_tps"],
                    r.get("first"),
                    r["depths"],
                )
                save(f, r)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
