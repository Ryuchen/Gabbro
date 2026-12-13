from contextlib import nullcontext
from collections import Counter
import json
import time
import mlx.core as mx
from s8 import stats,round8
import convert

def prompt(tok,secret,size):
    body='Remember this key: '+secret+'. '+('A green folder is on the table. '*size)
    question='\nReturn only the key from the first line.'
    return tok.apply_chat_template([dict(role='user',content=body+question)],tokenize=True,enable_thinking=False,add_generation_prompt=True)

def request(lm,tok,ids,num,quant):
    from omlx.custom_kernels.quant_matmul import ane
    stats.clear()
    active=mx.get_active_memory()
    mx.reset_peak_memory()
    saved=None
    cache=lm.make_cache()
    ane.ane_profile_set_enabled(True)
    ane.ane_profile_reset()
    output=[]
    trace=[]
    sizes=[]
    start=time.perf_counter()
    for i in range(num):
        if i and quant:
            cache=convert.unpack(lm.make_cache(),saved)
            saved=None
        x=mx.array([ids if not i else [output[-1]]])
        h=[]
        pos=mx.arange(x.shape[-1])[None]+(0 if not i else len(ids)+i-1)
        out=lm.model(x,cache=cache,position_ids=pos,capture_layer_ids=[],hidden_sink=h)
        logits=lm.lm_head(out[:,-1:])
        if quant:logits=round8(logits)
        token=mx.argmax(logits,axis=-1)
        if quant:
            saved=convert.pack(cache)
            cache=None
            arrays=[a for g in saved for y in g if isinstance(y,tuple) for a in y[:2]]
            mx.eval(token,logits,arrays)
            sizes.append(sum(a.nbytes for a in arrays))
        else:
            mx.eval(token,logits,[c.state for c in cache])
        output.append(token.item())
        trace.append(time.perf_counter()-start)
        assert mx.all(mx.isfinite(logits)).item()
        if not i:
            hidden=h[0][:,-1:]
            first=token
            print('first',len(ids),round(trace[0],3),output[0],stats['cpu_sdot'],stats['ane_z'],flush=True)
    profile=ane.ane_profile_snapshot()
    ane.ane_profile_set_enabled(False)
    draft=lm.mtp_forward(hidden,first,lm.make_mtp_cache())
    if quant:draft=round8(draft)
    mx.eval(draft)
    assert mx.all(mx.isfinite(draft)).item()
    counts=Counter()
    for name,value in stats.items():
        counts[name.split('.')[0]]+=value
    missing=[name for root in [lm,lm.get_mtp_module()] for _,mod in root.named_modules() if isinstance(mod,(convert.Linear,convert.Expert)) and not stats[name:=mod.name]]
    print('calls',counts,'miss',len(missing),missing[:5])
    return dict(n=len(ids),completion=num,ids=output,text=tok.decode(output),draft=mx.argmax(draft).item(),stats=dict(counts),unused=missing,ttft=trace[0],prefill=len(ids)/trace[0],decode=(num-1)/(trace[-1]-trace[0]),mem=active,peak=mx.get_peak_memory(),sizes=sizes,profile=profile)

def suite(e,lm,job,path):
    tok=e.tokenizer
    quant=job!='base'
    with convert.integer(lm) if quant else nullcontext():
        for trial,secret,size,num in [(0,'INK-42',0,2),(1,'EMBER-5179',1,12),(2,'VIOLET-7294',150,10)]:
            ids=prompt(tok,secret,size)
            if trial==2:
                assert len(ids)>=1024
                ids=ids[:64]+ids[-960:]
                assert secret in tok.decode(ids)
            r=request(lm,tok,ids,num,quant)
            print(job,trial,round(r['prefill'],2),round(r['decode'],2),r['text'][:90],r['stats'])
            with path.open('a') as f:print(json.dumps(dict(**r,mode=job,trial=trial,secret=secret)),file=f)
