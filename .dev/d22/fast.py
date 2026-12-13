from functools import cache

import mlx.core as mx

source = r"""
    const int lane=thread_index_in_simdgroup;
    const int i=(lane>>4)*4+((lane>>1)&3);
    const int j=(lane&8)/2+(lane&1)*2;
    const int M=X_shape[1];
    const int row=threadgroup_position_in_grid.y * (R*8);
    const int col=threadgroup_position_in_grid.x * (C*8);
    using H = simdgroup_matrix<half,8,8>;
    using F = simdgroup_matrix<float,8,8>;
    F accum[2][R][C];
    #pragma clang loop unroll(full)
    for(int p=0;p<2;++p){
        for(int r=0;r<R;r++) for(int c=0;c<C;c++) accum[p][r][c]=F(0.f);
        #pragma clang loop unroll_count(4)
        for(int k=p*1024;k<(p+1)*1024;k+=8){
            H a[R],b[C];
            #pragma clang loop unroll(full)
            for(int r=0;r<R;r++){
                int m=min(row+r*8+i,M-1);
                const half2 v=*(const device half2*)(X+m*2048+k+j);
                a[r].thread_elements()[0]=v.x;
                a[r].thread_elements()[1]=v.y;
            }
            #pragma clang loop unroll(full)
            for(int c=0;c<C;c++){
                const half2 v=*(const device half2*)(W+(k+i)*64+col+c*8+j);
                b[c].thread_elements()[0]=v.x;
                b[c].thread_elements()[1]=v.y;
            }
            #pragma clang loop unroll(full)
            for(int r=0;r<R;r++){
                #pragma clang loop unroll(full)
                for(int c=0;c<C;c++){
                    simdgroup_multiply_accumulate(accum[p][r][c],a[r],b[c],accum[p][r][c]);
                }
            }
        }
    }
    for(int r=0;r<R;r++) for(int c=0;c<C;c++){
        int m=row+8*r+i;
        int n=col+8*c+j;
        if(m<M){
            for(int e=0;e<2;e++){
                float value=accum[0][r][c].thread_elements()[e]+accum[1][r][c].thread_elements()[e];
                if(n<32) A[m*32+n+e]=half(value);
                else B[m*32+n-32+e]=half(value);
            }
        }
    }
"""


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="m1_ab_fast",
        input_names=["X", "W"],
        output_names=["A", "B"],
        source=source,
    )


def fused(x, w, r=4, c=4):
    if (
        x.ndim != 3
        or x.shape[0] != 1
        or x.shape[2] != 2048
        or not 1 <= x.shape[1] <= 16384
        or x.dtype != mx.float16
    ):
        raise ValueError("Expected FP16 [1,M,2048] with 1 <= M <= 16384")
    if w.shape != (2048, 64) or w.dtype != mx.float16:
        raise ValueError("Expected FP16 [2048,64] packed gates")
    if r not in (1, 2, 4, 8) or c not in (1, 2, 4, 8) or r * c > 16:
        raise ValueError("Unsupported tile")
    m = x.shape[1]
    return kernel()(
        inputs=[x, w],
        template=[("R", r), ("C", c)],
        grid=(32 * 8 // c, (m + 8 * r - 1) // (8 * r), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, m, 32)] * 2,
        output_dtypes=[mx.float16] * 2,
    )
