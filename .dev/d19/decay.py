import json

import mlx.core as mx
import mlx.nn as nn
from align import align
from common import OUT

from omlx.patches import qwen35_gdn_verify_fused as gdn


def evaluate(mode, x):
    with align(mode):
        kernel = mx.fast.metal_kernel(
            name="check_gdn_decay_" + mode,
            input_names=["a", "dt", "neg"],
            output_names=["y"],
            header=gdn._decay_header(),
            source="""
        const uint i=thread_position_in_grid.x;
        y[i]=gdn_decay(a[i],dt[0],neg[0]);
        """,
        )
        return kernel(
            inputs=[x, mx.zeros((1,), mx.float16), mx.array([-1.0], mx.float32)],
            grid=(x.size, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]


def main():
    patterns = mx.concatenate([mx.arange(0, 0x7C00), mx.arange(0x8000, 0xFC00)]).astype(
        mx.uint16
    )
    x = patterns.view(mx.float16)
    expected = mx.exp(-nn.softplus(x).astype(mx.float32))
    result = {}
    for mode in ("orig", "log", "exp", "both", "native"):
        y = evaluate(mode, x)
        delta = mx.abs(expected - y)
        j = mx.argmax(delta).item()
        result[mode] = dict(
            n=x.size,
            different=mx.sum(delta != 0).item(),
            max=mx.max(delta).item(),
            value=x[j].item(),
            expect=expected[j].item(),
            actual=y[j].item(),
        )
        print(mode, result[mode])
    (OUT / "decay-fixed.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
