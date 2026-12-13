import ctypes as ct
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

stats = Counter()
fast8 = mx.fast.metal_kernel(
    name="q4experiments_packed_a8",
    input_names=["x", "a", "w", "s", "b", "ids"],
    output_names=["y"],
    source="""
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
        int product=0, sumx=0;
        if(B==0){
        int4 acc=int4(0);
        const device char4* X=(const device char4*)x+xi*16;
        const device char4* W=(const device char4*)w+wi*16;
        #pragma unroll
        for(uint i=0;i<16;++i) acc+=int4(X[i])*int4(W[i]);
        product=acc.x+acc.y+acc.z+acc.w;
        value+=float(product)*a[xi]*s[wi];
        } else {
            const device uchar* u=(const device uchar*)w+wi*(B*8);
            for (uint j=0;j<8;j++){
                uint u0=0,u1=0;
                #pragma unroll
                for(uint c=0;c<B;c++){if(c<4)u0|=uint(u[j*B+c])<<(8*c);else u1|=uint(u[j*B+c])<<(8*(c-4));}
                #pragma unroll
                for(uint c=0;c<8;c++){
                    uint shift=B*c; uint word=shift<32?((u0>>shift)|(shift?u1<<(32-shift):0)):(u1>>(shift-32)); int code=int(word&((1u<<B)-1));
                    int act=int(x[xi*64+j*8+c]);
                    product+=act*code;
                    sumx+=act;
                }
            }
            value+=a[xi]*(float(product)*float(s[wi/RATIO])+float(sumx)*float(b[wi/RATIO]));
        }
    }
    value=simd_sum(value);
    if(lane==0) y[row*N+out]=T(value);
""",
)


def encode(x):
    assert x.shape[-1] % 64 == 0
    z = x.reshape(-1, 64).astype(mx.float32)
    scale = mx.max(mx.abs(z), axis=-1, keepdims=True) / 127
    codes = mx.clip(mx.round(z / mx.where(scale > 0, scale, 1)), -127, 127).astype(
        mx.int8
    )
    return mx.contiguous(codes.reshape(x.shape)), mx.contiguous(
        scale.reshape(*x.shape[:-1], -1)
    )


def decode(q, s, t):
    return (
        (q.reshape(-1, 64).astype(mx.float32) * s.reshape(-1, 1))
        .reshape(q.shape)
        .astype(t)
    )


def round8(x):
    return decode(*encode(x), x.dtype)


def run(q, a, w, s, dtype, ids=None, rep=1, bits=0, gs=64, bias=None):
    assert q.dtype == mx.int8 and a.dtype == mx.float32
    if bits:
        assert w.dtype == mx.uint32 and bits in (3, 4, 5, 6, 8) and gs in (64, 128)
        assert s.dtype == bias.dtype == mx.float16
    else:
        assert w.dtype == mx.int8 and s.dtype == mx.float32
        bias = s
    k = w.shape[-1] * 32 // bits if bits else w.shape[-1]
    n = w.shape[-2]
    assert q.shape[-1] == k and k % 64 == 0
    if ids is None:
        shape = q.shape[:-1] + (n,)
        route = False
        ids = mx.array([0], mx.int32)
    else:
        shape = ids.shape + (n,)
        assert ids.size == q.size // k * rep
        route = True
    rows = q.size // k * rep
    return fast8(
        inputs=[q, a, w, s, bias, ids],
        template=[
            ("T", dtype),
            ("B", bits),
            ("RATIO", gs // 64),
            ("N", n),
            ("G", k // 64),
            ("ROUTE", route),
            ("REP", rep),
        ],
        grid=(n * 32, rows, 1),
        threadgroup=(min(n, 4) * 32, 1, 1),
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]


lib = ct.CDLL(str(Path(__file__).with_name("packed.dylib")))
lib.project.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4
lib.project.restype = None


def cpu(q, a, p, n):
    args = [q, a, p.weight[:n], p.scales[:n], p.biases[:n]]
    mx.eval(args)
    k = q.shape[-1]
    assert p.group_size == 64 and p.bits in (5, 6, 8) and q.dtype == mx.int8
    assert a.dtype == mx.float32 and p.scales.dtype == p.biases.dtype == mx.float16
    assert (
        p.weight.dtype == mx.uint32
        and p.weight.shape[1] * 32 == k * p.bits
        and n <= p.weight.shape[0]
    )
    rows = q.size // k
    out = np.empty((rows, n), np.float32)
    refs = [np.asarray(z) for z in args] + [out]
    assert all(z.flags.c_contiguous for z in refs)
    lib.project(*(z.ctypes.data for z in refs), rows, n, k, p.bits)
    return mx.array(out).reshape(*q.shape[:-1], n)


class Linear(nn.Module):
    def __init__(self, m, name):
        super().__init__()
        self.name = name
        assert "bias" not in m
        if hasattr(m, "bits"):
            assert m.mode == "affine"
            self.bits = m.bits
            self.group_size = m.group_size
            self.weight, self.scales, self.biases = m.weight, m.scales, m.biases
            assert (
                self.weight is m.weight
                and self.scales is m.scales
                and self.biases is m.biases
            )
        else:
            assert m.weight.dtype == mx.float16
            self.bits = 0
            self.weight, self.scales = encode(m.weight)
            mx.eval(self.weight, self.scales)

    def forward(self, q, a, dtype, ids=None, rep=1, start=0):
        stats[self.name] += 1
        if self.bits == 0:
            return run(q, a, self.weight, self.scales, dtype)
        return run(
            q,
            a,
            self.weight[start:],
            self.scales[start:],
            dtype,
            ids,
            rep,
            self.bits,
            self.group_size,
            self.biases[start:],
        )

    def __call__(self, x, ids=None, rep=1):
        assert x.dtype == mx.float16
        return self.forward(*encode(x), x.dtype, ids, rep)
