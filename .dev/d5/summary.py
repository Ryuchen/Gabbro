from pathlib import Path
import json,csv,hashlib
from statistics import median
from collections import defaultdict,Counter
root=Path(__file__).resolve().parents[1]
folder=root/'results/d5'
def groups(tag):
    rows=defaultdict(list)
    for r in map(json.loads,(folder/(tag+'.jsonl')).open()):
        assert not r['cached_tokens'] and r['prompt_tokens']==1025 and r['completion_tokens']==(384 if tag=='confirm' else 128)
        assert hashlib.sha256(r['text'].encode()).hexdigest()==r['sha']
        if r['trial']:rows[r['profile'],r['variant']].append(r)
    return rows
def med(rs,key='gen_tps'):return median(r[key] for r in rs)
def agg(rs):return 1000*sum(r['completion_tokens'] for r in rs)/sum(r['tpot_ms']*(r['completion_tokens']-1) for r in rs)
def wins(a,b):return sum(r['gen_tps']>s['gen_tps'] for r,s in zip(a,b))
def same(a,b):return sum(r['sha']==s['sha'] for r,s in zip(a,b))
def stats(tag):
    for (p,v),data in sorted(groups(tag).items()):
        print(p,v,'p50',round(med(data),2),'total',round(agg(data),2),[r['gen_tps'] for r in data],dict(Counter(r['sha'][:7] for r in data)))
def bench(tag):
    obj=json.load((folder/(tag+'.json')).open())
    for k,t in obj.items():
        for a,b in [('base','gate'),('original','down')]:
            t1,t2=map(median,(t[a],t[b]))
            yield k,b,t1,t2,1-t2/t1,sum(x>y for x,y in zip(t[a],t[b]))
if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        if name in ('full','verify'):
            for m,k,a,b,g,w in bench(name):print(m,k,round(a,2),round(b,2),round(g*100,2),w)
        else:stats(name)
