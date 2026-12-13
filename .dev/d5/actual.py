from compact import make
from replay import get,runall
from omlx.patches import qwen35_moe_routed_decode as rd
import mlx.core as mx
from pathlib import Path
import json
from statistics import median
import random,time
slot='_omlx_routed_decode_plan'
base=[]
alts={}
def prepare():
    pass
def switch(e,routing):
    global base
    layers=e._adapter._language_model.model.layers
    if not base:
        assert routing=="base"
        return
    for layer,p in zip(layers,base):
        entry=layer.mlp.__dict__[slot]
        g,d=alts[routing] if routing!='base' else (None,None)
        layer.mlp.__dict__[slot]=(*entry[:-1],p._replace(window_gate_up_kernel=g or p.window_gate_up_kernel,window_down_kernel=d or p.window_down_kernel))
def validate():
    g=make('cast')
    d=make('cast',True)
    alts.update(gate=(g,None),down=(None,d),both=(g,d))
    w={i:(p.gate_up_operands,p.shared_gate_up_operands) for i,p in enumerate(base)}
    times={}
    for m in (2,3,4):
        dataset=get(m,range(40))
        scores=mx.concatenate([mx.load(f'.dev/tmp/d5/{pr}{m}.safetensors')['scores'] for pr in ('code_python','novel_en')])
        ss=[scores[j] for j in range(len(dataset))]
        mx.eval(ss)
        ref=mx.stack([t[3] for t in dataset])
        def run(fn):
            return runall(w,dataset,m,fn)
        def reduce(pcs):
            result=[rd._window_down(pcs[i],x,ids,score) for (i,_,ids,x),score in zip(dataset,ss)]
            mx.eval(result)
            return result
        plans=[p._replace(window_down_kernel=d) for p in base]
        stock=base[0].window_gate_up_kernel
        funcs={'base':lambda:run(stock),'gate':lambda:run(g),'original':lambda:reduce(base),'down':lambda:reduce(plans)}
        y=mx.stack(funcs['original']())
        for key,f in funcs.items():
            a=mx.stack(f())
            b=ref if key in ['base','gate'] else y
            neq=mx.sum(a.view(mx.uint16)!=b.view(mx.uint16)).item()
            print('match',m,key,neq,'of',a.size,flush=True)
            assert neq==0 and a.shape==b.shape
        timings={k:[] for k in funcs}
        rng=random.Random(855)
        order=list(funcs)
        for rep in range(10):
            rng.shuffle(order)
            for k in order:
                t=time.perf_counter()
                funcs[k]()
                timings[k].append(1e6*(time.perf_counter()-t)/len(dataset))
        times[m]=timings
        print('us',m,{k:round(median(v),2) for k,v in timings.items()},flush=True)
    Path('.dev/results/d5/full.json').write_text(json.dumps(times))
def audit(e,v):
    global base
    plans=[l.mlp.__dict__[slot][-1] for l in e._adapter._language_model.model.layers]
    assert len(plans)==40 and all(p.topk_kernel is None for p in plans)
    if not base:
        base=plans
        validate()
    g,d=alts.get(v.split('-')[0],(None,None))
    assert all(p.window_gate_up_kernel is (g or q.window_gate_up_kernel) and p.window_down_kernel is (d or q.window_down_kernel) for p,q in zip(plans,base))
    print("audit",v,len(plans))
