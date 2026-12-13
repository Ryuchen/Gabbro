#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { K = 2048, N = 512, REPEAT = 128 };
static int8_t w[N][K] __attribute__((aligned(64)));
static int8_t x[K] __attribute__((aligned(64)));
static int32_t y[N];

__attribute__((noinline)) static void project(void) {
    for (int i = 0; i < N; i++) {
        int32x4_t a = vdupq_n_s32(0), b = a, c = a, d = a;
        for (int j = 0; j < K; j += 64) {
            a = vdotq_s32(a, vld1q_s8(w[i]+j), vld1q_s8(x+j));
            b = vdotq_s32(b, vld1q_s8(w[i]+j+16), vld1q_s8(x+j+16));
            c = vdotq_s32(c, vld1q_s8(w[i]+j+32), vld1q_s8(x+j+32));
            d = vdotq_s32(d, vld1q_s8(w[i]+j+48), vld1q_s8(x+j+48));
        }
        y[i] = vaddvq_s32(vaddq_s32(vaddq_s32(a,b),vaddq_s32(c,d)));
    }
}

static void *test(void *arg) {
    const qos_class_t level = *(qos_class_t *)arg;
    if (pthread_set_qos_class_self_np(level, 0) || qos_class_self()!=level) abort();
    for (int i = 0; i < 32; ++i) project();
    uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (int i = 0; i < REPEAT; ++i) {
        project();
        __asm__ volatile("":::"memory");
    }
    uint64_t dt = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
    printf("%u,%.6f\n", qos_class_self(), dt/(1000.0*REPEAT));
    return NULL;
}

int main(void) {
    for (int j = 0; j < K; j++) x[j] = (j*17+2)%255-127;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < K; j++) w[i][j]=(i*19+j*7)%255-127;
    qos_class_t levels[] = {QOS_CLASS_BACKGROUND, QOS_CLASS_UTILITY, QOS_CLASS_USER_INITIATED};
    puts("qos,us_per_projection");
    for (int round = 0; round < 15; round++) {
        for (int k = 0; k < 3; k++) {
            pthread_t t;
            if (pthread_create(&t,NULL,test,&levels[(round+k)%3])) return 2;
            if (pthread_join(t,NULL)) return 3;
            for (int i = 0; i < N; i++) {
                int32_t sum = 0;
                for (int j = 0; j < K; j++) sum += x[j]*w[i][j];
                if (y[i]!=sum) return 4;
            }
        }
    }
}
