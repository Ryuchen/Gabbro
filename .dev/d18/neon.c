#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>

// Weights are [N/4, K/16, 4, 16]. Each accumulator owns one output.
int dot4(const int8_t *x, const int8_t *w, int32_t *y, int m, int n, int k, int jobs) {
    if (m<1 || n<4 || n%4 || k<16 || k%16 || k>131056 || jobs<1) return -1;
    const int blocks=(m+3)/4;
    dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t j) {
        for(int r=4*(int)(j*blocks/jobs);r<4*(int)((j+1)*blocks/jobs);r+=4) {
            for(int c=0;c<n;c+=4) {
                int32x4_t acc[4][4]={0};
                for(int p=0;p<k;p+=16) {
                    const int8x16x4_t b=vld1q_s8_x4(w+(size_t)c*k+4*p);
                    #pragma clang loop unroll(full)
                    for(int i=0;i<4;i++) {
                        const int8x16_t a=vld1q_s8(x+(size_t)(r+i<m?r+i:r)*k+p);
                        #pragma clang loop unroll(full)
                        for(int h=0;h<4;h++) acc[i][h]=vdotq_s32(acc[i][h],a,b.val[h]);
                    }
                }
                for(int i=0;i<4 && r+i<m;i++) {
                    int32x4_t a=vpaddq_s32(acc[i][0],acc[i][1]);
                    int32x4_t b=vpaddq_s32(acc[i][2],acc[i][3]);
                    vst1q_s32(y+(size_t)(r+i)*n+c,vpaddq_s32(a,b));
                }
            }
        }
    });
    return 0;
}
