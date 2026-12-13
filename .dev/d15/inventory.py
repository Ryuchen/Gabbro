import asyncio
from collections import Counter
import mlx.core as mx
from common import start
async def main():
    e,lm=await start()
    try:
        for host in (lm,lm.get_mtp_module()):
            c=Counter()
            for name,m in host.named_modules():
                w=getattr(m,"weight",None)
                if isinstance(w,mx.array):
                    key=(type(m).__name__,str(w.dtype),getattr(m,'bits',None),getattr(m,'group_size',None),w.shape)
                    c[key]+=1
                    if c[key]==1:print(name,key)
            print('counts',c)
        for t in (lm.model.layers[0],lm.model.layers[3],lm.model.layers[0].linear_attn,lm.model.layers[0].mlp,lm.model.layers[0].mlp.switch_mlp):
            print(type(t),type(t).__call__,list(t.keys())[:30])
        print('activeGB',mx.get_active_memory()/2**30)
        cache=lm.make_cache()
        y=lm(mx.array([[11,12,173,222]]),cache=cache)
        mx.eval(y.logits)
        for i in [0,1,3]:
            print('cache',i,type(cache[i]),{k:getattr(v,"shape",type(v).__name__) for k,v in vars(cache[i]).items()},[(a.shape,a.dtype) if hasattr(a,"shape") else type(a) for a in cache[i].state])
        print(y.logits.shape)
    finally:await e.stop()
asyncio.run(main())
