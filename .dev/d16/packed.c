#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
void project(const int8_t *x, const float *a, const uint8_t *w, const _Float16 *s, const _Float16 *b, float *y, int m, int n, int k, int bits) {
    dispatch_apply(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){
        const int ng=k/64;
        int8_t codes[k];
        const int zero=1<<(bits-1);
        for(int p=0;p<k;p+=8) {
            uint64_t word=0;
            for(int j=0;j<bits;j++) word|=(uint64_t)w[(i*k+p)/8*bits+j]<<(8*j);
            for(int j=0;j<8;j++) codes[p+j]=(int)((word>>(j*bits))&((1<<bits)-1))-zero;
        }
        for(int r=0;r<m;r++){
            float v=0;
            for(int g=0;g<ng;g++){
                int32x4_t d=vdupq_n_s32(0), sx=d;
                for(int p=0;p<64;p+=16){
                    int8x16_t u=vld1q_s8(x+r*k+64*g+p);
                    d=vdotq_s32(d,u,vld1q_s8(codes+64*g+p));
                    sx=vdotq_s32(sx,u,vdupq_n_s8(1));
                }
                int sum=vaddvq_s32(sx);
                v+=a[r*ng+g]*((vaddvq_s32(d)+zero*sum)*(float)s[i*ng+g]+sum*(float)b[i*ng+g]);
            }
            y[r*n+i]=v;
        }
    });
}
