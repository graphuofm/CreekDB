/* memaudit: a stand-in for libnvidia-ml.so.1 whose event wait starts failing at once after two normal timeouts,
   as a driver call does once the device state is bad. Only what src/common/gpu_neighbours.cpp calls. */
#include <unistd.h>
static int waits = 0;
int nvmlInit_v2(void) { return 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned index, void** device) { (void)index; *device = (void*)1; return 0; }
int nvmlEventSetCreate(void** set) { *set = (void*)1; return 0; }
int nvmlDeviceRegisterEvents(void* device, unsigned long long types, void* set) { (void)device; (void)types; (void)set; return 0; }
int nvmlEventSetWait_v2(void* set, void* data, unsigned timeoutMs) {
    (void)set; (void)data;
    if (waits < 2) { waits++; usleep(timeoutMs * 1000); return 10; /* NVML_ERROR_TIMEOUT */ }
    getppid(); /* a system call, as the real one makes */
    return 15; /* NVML_ERROR_GPU_IS_LOST */
}
int nvmlDeviceGetComputeRunningProcesses_v3(void* device, unsigned* count, void* infos) { (void)device; (void)infos; *count = 0; return 0; }
int nvmlSystemGetProcessName(unsigned pid, char* name, unsigned length) { (void)pid; if (length) name[0] = 0; return 0; }
