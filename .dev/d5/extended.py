from pathlib import Path
import sys
import mlx.core as mx
from omlx.patches import live_rows,qwen35_moe_routed_decode as rd
from tests.test_qwen35_moe_routed_decode import _block,_same_bits
root=Path.cwd()/'.dev/tmp/d3-main'
assert Path(rd.__file__).is_relative_to(root)
fmt=rd._Format(3,64,True)
sh=rd._Format(8,128,True)
gt=rd._Format(8,64,True)
block=_block(2048,512,top_k=8,experts=256,bits=3,dtype=mx.float16,seed=59)
plan=rd._build_plan(block)
orig=plan._replace(window_gate_up_kernel=rd._gate_up_window_kernel(fmt,sh,gt),window_down_kernel=rd._down_window_kernel(fmt,sh))
assert plan.window_gate_up_kernel is not orig.window_gate_up_kernel
assert plan.window_down_kernel is not orig.window_down_kernel
mx.random.seed(97413)
x=mx.random.normal((16,2048)).astype(mx.float16)
x[1:2]=0
x[2:3]*=0.00001
x[3:4]*=10
ids=mx.argsort(mx.random.uniform(shape=(16,256)))[:,:8]
ids[0]=mx.arange(248,256,dtype=mx.uint32)
scores=mx.softmax(mx.random.normal((16,8)),axis=-1).astype(mx.float16)
serial=mx.stack([rd.routed_decode(plan,x[j],ids[j],scores[j]) for j in range(16)])
mx.eval(serial)
assert mx.all(mx.isfinite(serial)).item()
for m in range(2,17):
    args=x[:m],ids[:m],scores[:m]
    expected=rd.routed_window(orig,*args)
    assert _same_bits(rd.routed_window(plan,*args),expected)
    assert _same_bits(expected,serial[:m])
    for n in {1,m-1}:
        with live_rows.window(mx.array([n]),m):
            y=rd.routed_window(plan,*args)
        assert _same_bits(y[:n],expected[:n])
    print("verified",m,"rows, normal and live")
print("15 widths pass")
