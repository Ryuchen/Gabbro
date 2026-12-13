from omlx.patches import qwen35_moe_routed_decode as rd
import mlx.core as mx
from collections import Counter
import json
from pathlib import Path
trace=[]
pl={}
window=rd.routed_window
down=rd._window_down
def traced(p,x,ids,scores):
    trace.append([p,x,ids,scores])
    return window(p,x,ids,scores)
def save_h(p,h,ids,scores):
    assert trace[-1][0] is p
    trace[-1].append(h)
    return down(p,h,ids,scores)
def prepare():
    rd.routed_window=traced
    rd._window_down=save_h
def switch(e,routing):
    trace.clear()
    pl.clear()
    for i,layer in enumerate(e._adapter._language_model.model.layers):pl[i]=layer.mlp
def audit(e,v):pass
def summarize(profile,variant,sha):
    names={id(l.__dict__['_omlx_routed_decode_plan'][-1]):i for i,l in pl.items()}
    assert len(names)==40
    ordered=[names[id(r[0])] for r in trace]
    assert ordered==list(range(40))*(len(trace)//40)
    m=int(variant[-1])+1
    assert all(o[1].shape==(m,2048) for o in trace)
    which=[i*40+l for i in [1,3,6,9,12,15,18,21] for l in range(40)]
    out={k:mx.stack([trace[i][j] for i in which]) for j,k in enumerate(['x','ids','scores','h'],1)}
    mx.eval(out)
    print(profile,variant,len(trace),{k:v.shape for k,v in out.items()},sha[:12])
    mx.save_safetensors(f'.dev/tmp/d5/{profile}{m}.safetensors',out)
    trace.clear()
