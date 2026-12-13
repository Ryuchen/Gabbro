#import <mach/mach_time.h>
#import <libproc.h>
#import <mach/mach.h>
#import <unistd.h>
#import <pthread/qos.h>
extern "C" int metrics(double *buf){
  rusage_info_v6 r;
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t*)&r)) return -1;
  static const double tick=[](){
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return 1e-6 * info.numer/info.denom;
  }();
  host_cpu_load_info_data_t cpu;
  mach_msg_type_number_t size=HOST_CPU_LOAD_INFO_COUNT;
  static auto host=mach_host_self();
  if (host_statistics(host,HOST_CPU_LOAD_INFO,(host_info_t)&cpu,&size))return -2;
  int i=0;
  buf[i++]=(r.ri_user_time+r.ri_system_time)*tick;
  buf[i++]=(r.ri_user_ptime+r.ri_system_ptime)*tick;
  buf[i++]=r.ri_instructions*1e-6;
  buf[i++]=r.ri_pinstructions*1e-6;
  buf[i++]=r.ri_cycles*1e-6;
  buf[i++]=r.ri_pcycles*1e-6;
  buf[i++]=r.ri_page_wait_time_mach*tick;
  buf[i++]=r.ri_diskio_bytesread;
  buf[i++]=r.ri_runnable_time*tick;
  buf[i++]=cpu.cpu_ticks[CPU_STATE_USER]+cpu.cpu_ticks[CPU_STATE_SYSTEM]+cpu.cpu_ticks[CPU_STATE_NICE];
  buf[i++]=cpu.cpu_ticks[CPU_STATE_IDLE];
  return i;
}
extern "C" int get_qos(){return qos_class_self();}
