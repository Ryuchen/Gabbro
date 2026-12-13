from unittest.mock import patch
from omlx.patches import qwen35_moe_routed_decode as rd
def kernel(name):
    old=rd._format_header
    def hdr(ns,fmt):
        s=old(ns,fmt)
        if ns!='rt':return s
        if name.startswith(("wide","pack","shift","uchar","vec","magic","byte")):
            from terms import header
            s=header(s,name)
        if name in ('u','u1','u2'):
            mode={'u':'full','u2':'2','u1':'disable'}[name]
            directive='unroll_count(2)' if mode=='2' else 'unroll('+mode+')'
            s=s.replace('  for (; k <','  #pragma clang loop '+directive+'\n  for (; k <')
        if name=='flat':
            s=s.replace('size_t row_a','uint row_a').replace('size_t row_b','uint row_b')
        if name=='vload':
            s=s.replace('    float sum = load_vector<T>(x, x_thread);','''    const device half4* xx=(const device half4*)x;
    float sum=0;
    for(int u=0;u<2;u++){
      float4 a=float4(xx[2*u]),b=float4(xx[2*u+1]);
      sum+=a.x+a.y+a.z+a.w+b.x+b.y+b.z+b.w;
      a*=float4(1,1./8,1./64,1./2);
      b*=float4(1./16,1./128,1./4,1./32);
      for(int q=0;q<4;q++){x_thread[8*u+q]=a[q];x_thread[8*u+4+q]=b[q];}
    }''')
        return s
    rd._gate_up_window_kernel.cache_clear()
    with patch.object(rd,'_format_header',hdr),patch.object(rd,'_name',lambda fmt:name+str(fmt.bits)):
        return rd._gate_up_window_kernel(rd._Format(3,64,True),rd._Format(8,128,True),rd._Format(8,64,True))
def kernels(names):
    return {name:(kernel(name),2,2) for name in ['stock',*names]}
