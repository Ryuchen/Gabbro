from pathlib import Path
import numpy as np
from functools import cache
from statistics import median
import random,time,json,sys
import mlx.core as mx
from omlx.patches import qwen35_moe_routed_decode as rd
D=Path('.dev')
d=next((D/'checkpoints').iterdir())
index=json.load(open(d/'model.safetensors.index.json'))['weight_map']
@cache
def meta(path):
    with open(path,'rb') as f:
        n=int.from_bytes(f.read(8),'little')
        return json.loads(f.read(n)),n+8
def param(i,name):
    key=f'language_model.model.layers.{i}.mlp.{name}'
    p=d/index[key]
    header,base=meta(p)
    o=header[key]
    dt=o['dtype']
    x=mx.array(np.memmap(p,mode='r',dtype={'U32':np.uint32,'BF16':np.uint16}[dt],shape=tuple(o['shape']),offset=base+o['data_offsets'][0]))
    return x if dt=='U32' else x.view(mx.bfloat16).astype(mx.float16)
full={}
def layer(i):
    keys=['weight','scales','biases']
    gu=[mx.concatenate([param(i,'switch_mlp.'+p+'_proj.'+k) for p in ['gate','up']],axis=1) for k in keys]
    shared=[param(i,p+'.'+k) for p in ['shared_expert.gate_proj','shared_expert.up_proj','shared_expert_gate'] for k in keys]
    mx.eval(gu,shared)
    full[i]=gu[0]
    return [rd._expert_view(w) for w in gu],shared
def get(m,layers):
    data=[]
    for p in ['code_python','novel_en']:
        v=mx.load(str(D/'tmp/d5'/(p+str(m)+'.safetensors')))
        mx.eval(v)
        for t in range(8):
            for i in layers:
                j=40*t+i
                data.append((i,v['x'][j],v['ids'][j],v['h'][j]))
    mx.eval([x[1:] for x in data])
    return data
def make_kernel():
    return rd._gate_up_window_kernel(rd._Format(3,64,True),rd._Format(8,128,True),rd._Format(8,64,True))
def runall(weights,data,m,fn,r=2,g=2):
    kw=dict(template=[('T',mx.float16),('K',2048),('NI',512),('RPS',r),('NSG',g),('TOPK',8),('NS',512),('M',m)],grid=(32,g*(1+4608//(r*g))*m,1),threadgroup=(32,g,1),output_shapes=[(m,4609)],output_dtypes=[mx.float16])
    out=[]
    for i,x,idx,ref in data:
        gu,shared=weights[i]
        out.append(fn(inputs=[x,*gu,idx,*shared],**kw)[0])
    mx.eval(out)
    return out
def bench(tag,candidates,nlayers=8,reps=10,ms=(2,3,4),store=None):
    layers=list(range(0,40,40//nlayers))
    weights={i:layer(i) for i in layers}
    print('loaded',layers)
    raw={}
    for m in ms:
        data=get(m,layers)
        ref=mx.stack([t[3] for t in data]).view(mx.uint16)
        mx.eval(ref)
        valid={}
        for name,(fn,r,g) in candidates.items():
            w=weights if store is None else store(name,weights)
            run=lambda s=data,f=fn,r=r,g=g,w=w:runall(w,s,m,f,r,g)
            got=mx.stack(run()).view(mx.uint16)
            neq=mx.sum(got!=ref).item()
            print('match',m,name,neq,'of',ref.size)
            if name=='stock':assert neq==0
            if neq==0:valid[name]=run
        assert 'stock' in valid
        times={name:[] for name in valid}
        order=list(valid)
        rng=random.Random(741)
        for j in range(reps):
            rng.shuffle(order)
            for name in order:
                t=time.perf_counter()
                valid[name]()
                times[name].append((time.perf_counter()-t)*1e6/len(data))
        print('us',m,{k:round(median(v),2) for k,v in times.items()})
        raw[m]=times
        (D/'results/d5'/(tag+'.json')).write_text(json.dumps(raw))
if __name__=="__main__":
    from variant import kernels
    bench(sys.argv[1],kernels(sys.argv[2:]),8,12)
