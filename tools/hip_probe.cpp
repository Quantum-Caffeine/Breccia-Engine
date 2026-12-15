// Minimal HIP probe used for StrataMix P3.1 (Windows / ROCm 7.2).
// Build (from a Visual Studio x64 developer prompt):
//   hipcc --offload-arch=gfx1201 -O2 -o hip_probe.exe tools/hip_probe.cpp
//   hipcc --offload-arch=gfx1201 --offload-arch=gfx1036 -O2 -o hip_probe_multi.exe tools/hip_probe.cpp
// Run: hip_probe.exe [device-index]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void add_one(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] + 1.0f;
}

static bool probe_device(int d, int runtime_ver, int driver_ver, int count) {
    hipDeviceProp_t p;
    std::memset(&p, 0, sizeof(p));
    if (hipGetDeviceProperties(&p, d) != hipSuccess) {
        std::printf("device %d: hipGetDeviceProperties failed\n", d);
        return false;
    }
    std::printf("device %d:\n", d);
    std::printf("  name=%s\n", p.name);
    std::printf("  gcnArchName=%s\n", p.gcnArchName);
    std::printf("  arch major.minor=%d.%d\n", p.major, p.minor);
    std::printf("  integrated=%d multiGpuBoard=%d\n", p.integrated, p.isMultiGpuBoard);
    std::printf("  totalGlobalMem=%llu bytes (%.2f GB)\n", (unsigned long long)p.totalGlobalMem, p.totalGlobalMem / 1073741824.0);
    std::printf("  multiProcessorCount=%d warpSize=%d\n", p.multiProcessorCount, p.warpSize);
    std::printf("  clockRate=%d kHz memoryClockRate=%d kHz memoryBusWidth=%d bits\n", p.clockRate, p.memoryClockRate, p.memoryBusWidth);
    std::printf("  l2CacheSize=%d sharedMemPerBlock=%zu\n", p.l2CacheSize, (size_t)p.sharedMemPerBlock);
    std::printf("  runtime=%d driver=%d\n", runtime_ver, driver_ver);

    hipError_t se = hipSetDevice(d);
    if (se != hipSuccess) {
        std::printf("  hipSetDevice failed: %s (%d)\n", hipGetErrorString(se), (int)se);
        return false;
    }
    int cur = -1;
    if (hipGetDevice(&cur) == hipSuccess) std::printf("  hipGetDevice after set=%d\n", cur);
    (void)hipGetLastError();
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        std::printf("  hipMemGetInfo free=%zu total=%zu\n", free_b, total_b);
    }
    // Querying an out-of-range peer ordinal sets a sticky last error on this runtime; stay in range and clear it.
    int peer_ok = 0;
    for (int o = 0; o < count; ++o) {
        if (o == d) continue;
        int can = -1;
        if (hipDeviceCanAccessPeer(&can, d, o) == hipSuccess && can == 1) ++peer_ok;
    }
    std::printf("  peers_accessible=%d\n", peer_ok);
    (void)hipGetLastError();

    const int n = 256;
    float* h = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i) h[i] = (float)i;
    float* dev = nullptr;
    if (hipMalloc((void**)&dev, n * sizeof(float)) != hipSuccess) {
        std::printf("  hipMalloc failed\n");
        free(h);
        return false;
    }
    if (hipMemcpy(dev, h, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("  hipMemcpy H2D failed\n");
        hipFree(dev);
        free(h);
        return false;
    }
    (void)hipGetLastError();
    hipLaunchKernelGGL(add_one, dim3((n + 63) / 64), dim3(64), 0, 0, dev, n);
    hipError_t le = hipGetLastError();
    if (le != hipSuccess) {
        std::printf("  kernel launch failed: %s (%d)\n", hipGetErrorString(le), (int)le);
        hipFree(dev);
        free(h);
        return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        std::printf("  hipDeviceSynchronize failed\n");
        hipFree(dev);
        free(h);
        return false;
    }
    if (hipMemcpy(h, dev, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("  hipMemcpy D2H failed\n");
        hipFree(dev);
        free(h);
        return false;
    }
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (h[i] != (float)i + 1.0f) { ok = false; break; }
    }
    std::printf("  kernel add_one: %s\n", ok ? "OK (256/256 values)" : "MISMATCH");
    hipFree(dev);
    free(h);
    return ok;
}

int main(int argc, char** argv) {
    int runtime_ver = 0, driver_ver = 0;
    hipRuntimeGetVersion(&runtime_ver);
    hipDriverGetVersion(&driver_ver);
    std::printf("hipRuntimeGetVersion=%d hipDriverGetVersion=%d\n", runtime_ver, driver_ver);
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) {
        std::printf("hipGetDeviceCount failed: %s (%d)\n", hipGetErrorString(e), (int)e);
        return 1;
    }
    std::printf("hipGetDeviceCount=%d\n", count);
    int only = argc > 1 ? atoi(argv[1]) : -1;
    int failures = 0;
    for (int d = 0; d < count; ++d) {
        if (only >= 0 && d != only) continue;
        if (!probe_device(d, runtime_ver, driver_ver, count)) ++failures;
    }
    return failures == 0 ? 0 : 2;
}
