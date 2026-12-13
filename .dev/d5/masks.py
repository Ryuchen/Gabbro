from pathlib import Path
import numpy as np
import re,ast
def constant(file,key):
    tree=ast.parse(Path(file).read_text())
    for item in tree.body:
        if isinstance(item,ast.Assign) and getattr(item.targets[0],'id',None)==key:
            return ast.literal_eval(item.value)
    raise ValueError(key)
old=constant('omlx/patches/moe_verify_gather.py','_HEADER')
sec=old[old.index('  } else if (BITS == 3)',old.index('inline float qdot_n')):]
sec=sec[:sec.index('  } else if (BITS == 4)')]
ref=re.findall(r'accum \+= \(w\[(\d)\] & (0x[a-f0-9]+)\) \* (.*);',sec)
new=constant('omlx/patches/qwen35_moe_routed_decode.py','_QDOT3_WORDS')
terms=re.findall(r'accum \+= half\(ushort\(us\[(\d)\] & (0x[a-f0-9]+)u\)\) \* (.*);',new)
assert len(terms)==20 and len(ref)==10
values=np.arange(65536,dtype=np.uint16)
for j,(word,mask,x) in enumerate(terms):
    byte,original,y=ref[j%10]
    byte=int(byte)+3*(j//10)
    assert int(word)==byte//2
    assert int(re.search(r'x\[(\d+)\]',x)[1])==int(re.search(r'x_thread\[(\d+)\]',y)[1])+8*(j//10)
    orig=((values>>(8*(byte%2)))&int(original,16)).astype(np.float32)
    scaled=(values&int(mask,16)).astype(np.float16).astype(np.float32)
    if '* 256' in x:scaled*=256
    if '/ 256' in x:scaled/=256
    if '* 256' in y:orig*=256
    np.testing.assert_array_equal(orig,scaled)
print(len(terms),'terms',len(values),'words each',len(terms)*len(values),'comparisons passed')
