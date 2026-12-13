from pathlib import Path

src = Path(".dev/compare_decode.py").read_text()
src = (
    """import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""
    + src
)
i = src.index("def configure(")
src = (
    src[:i]
    + """from collections import Counter
from omlx.patches import row_exact_qmv as qmv
seen=Counter()
original_geometry=qmv._launch_geometry
orig=qmv._Plan.__init__
def init(self,linear,x,rows):
    bits,k,n=linear.bits,x.shape[-1],linear.weight.shape[0]
    cond=(bits,k,n) in ((5,2048,8192),(6,2048,8192),(8,2048,4096),(8,4096,2048)) and rows in (2,3,4) and linear.group_size==64 and x.dtype==mx.float16
    if cond and mode in ('tile','both'):
        rps=4 if bits!=5 or rows==2 else (2 if rows==3 else 1)
        with patch.object(qmv,'_launch_geometry',return_value=(rows,rps)):
            orig(self,linear,x,rows)
    else:
        orig(self,linear,x,rows)
    if cond:seen[bits,k,n,rows,dict(self.template)['ROWS'],dict(self.template)['RPS']]+=1
qmv._Plan.__init__=init
cache={}
mode='stock'
def switch(e,routing):
    global mode
    lm=e._adapter._language_model
    if routing==mode:return
    for name,l in lm.named_modules():
        old=l.__dict__.get('_omlx_row_exact_plans')
        if old is not None:
            cache[id(l),mode]=old
            object.__setattr__(l,'_omlx_row_exact_plans',cache.get((id(l),routing),{}))
    mode=routing
"""
    + src[i:]
)
src = src.replace(
    'rd._TOPK_FOLD_MAX_ROWS = {"stock": 3, "split": 0, "one": 1}[routing]',
    """switch(e,routing)
    rd._TOPK_FOLD_MAX_ROWS = 0 if routing in ('split','both') else 3""",
)
src = src.replace(
    'out = D / "results" / "decode"', 'out = D / "results" / "d2"'
).replace(
    "                    text = t.last.text",
    """                    if seen:
                        print('shapes',v,seen)
                        seen.clear()
                    text = t.last.text""",
)
src = src.replace(
    "for v in a.variants[:: 1 if j % 2 == 0 else -1]:",
    "for v in a.variants[j%len(a.variants):]+a.variants[:j%len(a.variants)]:",
)
Path(".dev/d2/probe.py").write_text(src)
