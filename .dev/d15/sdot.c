#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
void project(const int8_t *x, const float *a, const int8_t *w, const float *s, float *y, int m, int n, int k){
    dispatch_apply(m,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t r){
        for(int i=0;i<n;++i){
            float v=0;
            for(int j=0;j<k;j+=64){
                int32x4_t d=vdupq_n_s32(0);
                for(int p=0;p<64;p+=16)
                    d=vdotq_s32(d,vld1q_s8(x+r*k+j+p),vld1q_s8(w+i*k+j+p));
                v+=vaddvq_s32(d)*a[(r*k+j)/64]*s[(i*k+j)/64];
            }
            y[r*n+i]=v;
        }
    });
}
