#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <sys/resource.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

struct packet {
    uint32_t key;
    uint8_t version[6];
    struct { uint16_t ver, size; uint32_t data[3]; } limit;
    struct { uint32_t size, type; uint8_t flags; } info;
    uint8_t result, status, command;
    uint32_t index;
    uint8_t bytes[32];
};

static io_connect_t handle;
static int query(struct packet *p, struct packet *out) {
    size_t n = sizeof(*out);
    kern_return_t rc = IOConnectCallStructMethod(handle,2,p,sizeof(*p),out,&n);
    return rc == KERN_SUCCESS && n == sizeof(*out) && out->result == 0;
}

int open_sensor(void) {
    io_service_t dev=IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    if (!dev) return 1;
    kern_return_t rc=IOServiceOpen(dev,mach_task_self(),0,&handle);
    IOObjectRelease(dev);
    if(rc) return 2;
    struct packet input = {.key='PSTR',.command=9}, out={0};
    if(!query(&input,&out))return 3;
    if(out.info.type!='flt ' || out.info.size!=4)return 4;
    return 0;
}
float watts(void) {
    struct packet in={.key='PSTR',.command=5,.info.size=4},out={0};
    float val;
    if(!query(&in,&out))return -1;
    memcpy(&val,out.bytes,sizeof(val));
    return val;
}
void close_sensor(void) {if(handle) IOServiceClose(handle);handle=0;}
uint64_t process_nj(void) {
    struct rusage_info_v6 r={0};
    if(proc_pid_rusage(getpid(),RUSAGE_INFO_V6,(rusage_info_t*)&r))return 0;
    return r.ri_energy_nj;
}
