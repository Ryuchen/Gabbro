from functools import cache
from pathlib import Path

import mlx.core as mx

d = Path(__file__).resolve().parents[1]
out = d / "results/d22"
tmp = d / "tmp/d22"


def inputs():
    return mx.load(str(tmp / "gates.safetensors"))


def get(data, n):
    x = data[(n[:-1] + "a" if n[-1] == "b" else n) + "x"]
    return (
        x,
        tuple(data[n + k] for k in ("weight", "scales", "biases")),
        data[n + "ref"],
    )


def deq(w):
    return mx.dequantize(*w, group_size=64, bits=8)


def orig(x, w):
    return mx.quantized_matmul(x, *w, group_size=64, bits=8, transpose=True)


source = r"""
    const int lane = thread_index_in_simdgroup;
    const int i = (lane / 16) * 4 + (lane / 2) % 4;
    const int j = (lane & 1) * 2 + (lane & 8) / 2;
    const int M = X_shape[1];
    const int row = threadgroup_position_in_grid.y * (8*R);
    const int col = threadgroup_position_in_grid.x * (8*C);
    using H = simdgroup_matrix<half,8,8>;
    using F = simdgroup_matrix<float,8,8>;
    float2 total[R][C];
    for(int r=0;r<R;r++) for(int c=0;c<C;c++) total[r][c]=float2(0);
    for(int p=0;p<P;p++){
        F sum[R][C];
        for(int r=0;r<R;r++) for(int c=0;c<C;c++) sum[r][c]=F(0.f);
        for(int k=p*(2048/P);k<(p+1)*(2048/P);k+=8){
            H a[R], b[C];
            for(int r=0;r<R;r++){
                int m=min(row+r*8+i,M-1);
                a[r].thread_elements()[0]=X[m*2048+k+j];
                a[r].thread_elements()[1]=X[m*2048+k+j+1];
            }
            for(int c=0;c<C;c++){
                int n=col+c*8+j;
                b[c].thread_elements()[0]=W[(N==1?0:n)*2048+k+i];
                b[c].thread_elements()[1]=W[(N==1?0:n+1)*2048+k+i];
            }
            for(int r=0;r<R;r++) for(int c=0;c<C;c++)
                simdgroup_multiply_accumulate(sum[r][c],a[r],b[c],sum[r][c]);
        }
        for(int r=0;r<R;r++) for(int c=0;c<C;c++){
            total[r][c]+=float2(sum[r][c].thread_elements()[0],sum[r][c].thread_elements()[1]);
        }
    }
    for(int r=0;r<R;r++) for(int c=0;c<C;c++){
        int m=row+8*r+i;
        int n=col+8*c+j;
        if(m<M && n<N){
            Y[m*N+n]=half(total[r][c].x);
            if(N>1)Y[m*N+n+1]=half(total[r][c].y);
        }
    }
"""


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="m1_gate_stable", input_names=["X", "W"], output_names=["Y"], source=source
    )


def run(x, w, p=2, r=2, c=2):
    if (
        x.ndim != 3
        or x.shape[0] != 1
        or x.shape[2] != 2048
        or not 1 <= x.shape[1] <= 16384
        or x.dtype != mx.float16
    ):
        raise ValueError("Expected FP16 [1,M,2048] with 1 <= M <= 16384")
    if w.dtype != mx.float16 or w.shape not in ((1, 2048), (32, 2048), (64, 2048)):
        raise ValueError("Expected FP16 gate weight")
    n = w.shape[0]
    if n == 1:
        c = 1
    if (
        p not in (1, 2, 4, 8, 16)
        or r not in (1, 2, 4, 8)
        or c not in (1, 2, 4, 8)
        or (n > 1 and n % (8 * c))
        or r * c > 16
    ):
        raise ValueError("Unsupported tile or split count")
    m = x.shape[1]
    return kernel()(
        inputs=[x, w],
        template=[("N", n), ("P", p), ("R", r), ("C", c)],
        grid=(32 * max(1, n // (8 * c)), (m + 8 * r - 1) // (8 * r), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.float16],
    )[0]
