#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define ARRAY_SIZE (1 << 20)
#define THREADS_PER_BLOCK 256

__global__ void reduceKernel(const float *input, float *partialSum, int n) {
    __shared__ float sdata[THREADS_PER_BLOCK];

    unsigned int tid = threadIdx.x;
    unsigned int index = blockIdx.x * blockDim.x * 2 + tid;
    float sum = 0.0f;

    if (index < n) {
        sum = input[index];
    }
    if (index + blockDim.x < n) {
        sum += input[index + blockDim.x];
    }

    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partialSum[blockIdx.x] = sdata[0];
    }
}

int main() {
    int n = ARRAY_SIZE;
    size_t size = n * sizeof(float);

    float *h_input = (float *)malloc(size);
    if (!h_input) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    for (int i = 0; i < n; ++i) {
        h_input[i] = 1.0f * (i + 1);
    }

    float *d_input = NULL;
    float *d_partial = NULL;
    int blocks = (n + THREADS_PER_BLOCK * 2 - 1) / (THREADS_PER_BLOCK * 2);
    size_t partialSize = blocks * sizeof(float);

    cudaMalloc((void **)&d_input, size);
    cudaMalloc((void **)&d_partial, partialSize);

    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

    reduceKernel<<<blocks, THREADS_PER_BLOCK>>>(d_input, d_partial, n);
    cudaDeviceSynchronize();

    float *h_partial = (float *)malloc(partialSize);
    cudaMemcpy(h_partial, d_partial, partialSize, cudaMemcpyDeviceToHost);

    float total = 0.0f;
    for (int i = 0; i < blocks; ++i) {
        total += h_partial[i];
    }

    printf("Reduction result for %d elements: %.2f\n", n, total);

    cudaFree(d_input);
    cudaFree(d_partial);
    free(h_input);
    free(h_partial);

    return 0;
}
