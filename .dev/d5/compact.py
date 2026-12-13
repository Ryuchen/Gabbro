from replay import *
from variant import kernel
from terms import header
from unittest.mock import patch
from functools import cache
import re
def compact(s,kind):
    s=header(s,'wide_fp16')
    a=s.index('    const device ushort* us')
    b=s.index('  } else if (BITS == 4)',a)
    body=s[a:b]
    body=re.sub(r'float\(half\(ushort\(us\[(\d)\] & ushort\((\d+)\)\)\)\)',lambda m:f"half(us[{m[1]}] & 0x{int(m[2]):04x}u)",body)
    body=re.sub(r'\((x_thread\[\d+\])\)',r'\1',body).replace('* 0.00390625f','/ 256.0f')
    if 'cast' in kind:
        body=re.sub(r'half\((us\[.\] & 0x....u)\)',r'half(ushort(\1))',body)
    if 'pr' in kind:
        body=body.replace('const device ushort* us = (const device ushort*)w;', 'const ushort3 us=ushort3(*(const device packed_ushort3*)w);')
    if 'alt' in kind:
        body=re.sub(r'\((x_thread\[\d+\]) / 256.0f\)',r'\1',body)
        s=s[:a]+body+s[b:]
        start=s.index('  } else if (BITS == 3)')
        end=s.index('  } else if (BITS == 4)',start)
        load=s[start:end]
        for j in (3,4,5,8,9,10,14,15):
            offset=((j*3)%8)+8
            load=load.rstrip()+f'\n    x_thread[{j}] = x[{j}] / {1<<offset}.0f;\n'
        s=s[:start]+load+s[end:]
        return s
    return s[:a]+body+s[b:]
def make(name,down=False):
    old=rd._format_header
    def hdr(ns,fmt):
        s=old(ns,fmt)
        if ns in ('rt','rd') and name!='stock':
            if name.startswith(('wide','pack','uchar','byte')):return header(s,name)
            return compact(s,name)
        return s
    for f in (rd._down_window_kernel,rd._gate_up_window_kernel):f.cache_clear()
    with patch.object(rd,'_format_header',hdr),patch.object(rd,'_name',lambda fmt:name+str(fmt.bits)):
        if down:return rd._down_window_kernel(rd._Format(3,64,True),rd._Format(8,128,True))
        return make_kernel()
if __name__=="__main__":
    fns={n:(make(n),2,2) for n in ('stock','wide_fp16','pack_fp16','short','cast','prcast','altcast','alt')}
    bench('compact',fns,8,16)
