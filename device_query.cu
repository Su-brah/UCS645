#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("Found %d CUDA device(s)\n\n", deviceCount);
    for (int dev = 0; dev < deviceCount; dev++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev);

        printf("Device %d: %s\n", dev, prop.name);
        printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
        printf("  Total global memory: %.2f MB\n", prop.totalGlobalMem / (1024.0f * 1024.0f));
        printf("  Total constant memory: %d bytes\n", prop.totalConstMem);
        printf("  Shared memory per block: %zu bytes\n", prop.sharedMemPerBlock);
        printf("  Warp size: %d\n", prop.warpSize);
        printf("  Max threads per block: %d\n", prop.maxThreadsPerBlock);
        printf("  Max block dimensions: x=%d, y=%d, z=%d\n",
               prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("  Max grid dimensions: x=%d, y=%d, z=%d\n",
               prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        printf("  Max threads per multiprocessor: %d\n", prop.maxThreadsPerMultiProcessor);
        printf("  Multi-processor count: %d\n", prop.multiProcessorCount);
        printf("  Memory clock rate: %.2f MHz\n", prop.memoryClockRate / 1000.0f);
        printf("  Memory bus width: %d bits\n", prop.memoryBusWidth);
        printf("  L2 cache size: %d bytes\n", prop.l2CacheSize);
        printf("  Pitch alignment: %zu bytes\n", prop.texturePitchAlignment);
        printf("  Concurrent kernels: %s\n", prop.concurrentKernels ? "Yes" : "No");
        printf("  Device overlap: %s\n", prop.deviceOverlap ? "Yes" : "No");
        printf("  ECC enabled: %s\n", prop.ECCEnabled ? "Yes" : "No");
        printf("  Integrated: %s\n", prop.integrated ? "Yes" : "No");
        printf("  Unified addressing: %s\n", prop.unifiedAddressing ? "Yes" : "No");
        printf("  PCI bus ID: %d, device ID: %d, domain ID: %d\n",
               prop.pciBusID, prop.pciDeviceID, prop.pciDomainID);
        printf("\n");
    }

    return 0;
}
