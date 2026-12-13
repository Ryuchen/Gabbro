import ctypes as ct
from collections import Counter
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

stats=Counter()
fast8=mx.fast.metal_kernel(name="q4experiments_s8",input_names=["x","a","w","s","ids"],output_names=["y"],source="""
    uint lane=thread_index_in_simdgroup;
    uint row=thread_position_in_grid.y;
    uint out=thread_position_in_grid.x/32;
    if(out>=N) return;
    uint expert=ROUTE?uint(ids[row]):0;
    uint src=row/REP;
    float value=0;
    for(uint g=lane;g<G;g+=32){
        uint xi=src*G+g;
        uint wi=(expert*N+out)*G+g;
        int4 acc=int4(0);
        const device char4* X=(const device char4*)x+xi*16;
        const device char4* W=(const device char4*)w+wi*16;
        #pragma unroll
        for(uint i=0;i<16;++i) acc+=int4(X[i])*int4(W[i]);
        int dot=acc.x+acc.y+acc.z+acc.w;
        value+=float(dot)*a[xi]*s[wi];
    }
    value=simd_sum(value);
    if(lane==0) y[row*N+out]=T(value);
""")
def encode(x):
    assert x.shape[-1]%64==0
    z=x.reshape(-1,64).astype(mx.float32)
    scale=mx.max(mx.abs(z),axis=-1,keepdims=True)/127
    codes=mx.clip(mx.round(z/mx.where(scale>0,scale,1)), -127,127).astype(mx.int8)
    return mx.contiguous(codes.reshape(x.shape)),mx.contiguous(scale.reshape(*x.shape[:-1],-1))
def decode(q,s,t):
    return (q.reshape(-1,64).astype(mx.float32)*s.reshape(-1,1)).reshape(q.shape).astype(t)
def round8(x):
    return decode(*encode(x),x.dtype)
def run(q,a,w,s,dtype,ids=None,rep=1):
    assert w.dtype==q.dtype==mx.int8 and a.dtype==s.dtype==mx.float32
    k=w.shape[-1]
    n=w.shape[-2]
    assert q.shape[-1]==k and k%64==0
    if ids is None:
        shape=q.shape[:-1]+(n,)
        route=False
        ids=mx.array([0],mx.int32)
    else:
        shape=ids.shape+(n,)
        assert ids.size==q.size//k*rep
        route=True
    rows=q.size//k*rep
    return fast8(inputs=[q,a,w,s,ids],template=[('T',dtype),('N',n),('G',k//64),('ROUTE',route),('REP',rep)],grid=(n*32,rows,1),threadgroup=(min(n,4)*32,1,1),output_shapes=[shape],output_dtypes=[dtype])[0]

lib=ct.CDLL(str(Path(__file__).with_name('sdot.dylib')))
lib.project.argtypes=[ct.c_void_p]*5+[ct.c_int]*3
lib.project.restype=None
def cpu(q,a,w,s):
    mx.eval(q,a,w,s)
    rows=q.size//q.shape[-1]
    out=np.empty((rows,w.shape[0]),np.float32)
    args=[np.asarray(z) for z in [q,a,w,s]]+[out]
    assert all(z.flags.c_contiguous for z in args)
    lib.project(*(z.ctypes.data for z in args),rows,w.shape[0],w.shape[1])
    return mx.array(out).reshape(*q.shape[:-1],w.shape[0])
class Linear(nn.Module):
    def __init__(self,m,name):
        super().__init__()
        self.name=name
        assert 'bias' not in m
        if hasattr(m,'bits'):
            assert m.mode=='affine'
            weight=mx.dequantize(m.weight,m.scales,m.biases,bits=m.bits,group_size=m.group_size)
        else:
            weight=m.weight
        self.weight,self.s=encode(weight)
        mx.eval(self.weight,self.s)
    def __call__(self,x,ids=None,rep=1):
        stats[self.name]+=1
        return run(*encode(x),self.weight,self.s,x.dtype,ids,rep)

class Expert(nn.Module):
    def __init__(self,m,name):
        super().__init__()
        self.name=name
        self.weight,self.scales,self.biases=m.weight,m.scales,m.biases
        self.bits=m.bits
        assert m.group_size==64 and m.mode=='affine'
    def __call__(self,x,ids,rep=1):
        from omlx.custom_kernels.quant_matmul import fast
        stats[self.name]+=1
        args=(self.weight,self.scales,self.biases)
        if ids.size<32:
            args=[mx.take(a,ids.reshape(-1),axis=0) for a in args]
            ids=mx.arange(ids.size).reshape(ids.shape)
        weight=mx.dequantize(*args,bits=self.bits,group_size=64)
        w,s,_=fast.oq_a8_quantize(mx.contiguous(weight),act_mode=1)
        result=run(*encode(x),w,s,x.dtype,ids,rep)
        if ids.size>=32:mx.eval(result)
        return result
