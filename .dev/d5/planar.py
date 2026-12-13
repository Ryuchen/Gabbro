from replay import *
from variant import kernel
from terms import header
from unittest.mock import patch
def change(name):
    old=rd._format_header
    def hdr(ns,fmt):
        s=old(ns,fmt)
        if ns!='rt':return s
        s=header(s,'wide_fp16' if name.endswith('h') else 'wide')
        s=s.replace('const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;', 'const int lane_w = int(simd_lid) * 2;')
        return s.replace('us[2]','us[64]').replace('us[1]','us[32]')
    rd._gate_up_window_kernel.cache_clear()
    with patch.object(rd,'_format_header',hdr),patch.object(rd,'_name',lambda fmt:name+str(fmt.bits)):
        return make_kernel()
reordered={}
def store(name,weights):
    if not name.startswith('plane'):return weights
    if not reordered:
        for i,(gu,shared) in weights.items():
            w=gu[0]
            raw=full[i]
            rearranged=mx.contiguous(raw.view(mx.uint16).reshape((-1,32,3)).transpose(0,2,1)).reshape(256,1024,384).view(mx.uint32)
            mx.eval(rearranged)
            reordered[i]=([rd._expert_view(rearranged),*gu[1:]],shared)
    return reordered
if __name__=="__main__":
    fns={n:(change(n) if n.startswith('plane') else kernel(n),2,2) for n in ('stock','wide_fp16','plane','planeh')}
    bench('plane',fns,8,18,store=store)
