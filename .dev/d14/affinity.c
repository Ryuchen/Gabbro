#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <sys/sysctl.h>
#include <stdint.h>

int main(void) {
    thread_affinity_policy_data_t tag = {.affinity_tag = 1};
    thread_port_t self = mach_thread_self();
    kern_return_t result = thread_policy_set(self, THREAD_AFFINITY_POLICY,
                                          (thread_policy_t)&tag, THREAD_AFFINITY_POLICY_COUNT);
    printf("THREAD_AFFINITY_POLICY result=%d %s\n", result, mach_error_string(result));
    mach_port_deallocate(mach_task_self(), self);
    qos_class_t levels[] = {QOS_CLASS_UTILITY, QOS_CLASS_USER_INITIATED};
    for (size_t i = 0; i < 2; ++i) {
        int rc = pthread_set_qos_class_self_np(levels[i], 0);
        printf("QoS requested=%u result=%d observed=%u\n", levels[i], rc, qos_class_self());
    }
    return 0;
}
