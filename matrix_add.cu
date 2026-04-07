#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define WIDTH 4096
#define HEIGHT 4096

__global__ void matrixAdd(const int *A, const int *B, int *C, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int idx = row * width + col;
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    int width = WIDTH;
    int height = HEIGHT;
    int numElements = width * height;
    size_t size = numElements * sizeof(int);

    int *h_A = (int *)malloc(size);
    int *h_B = (int *)malloc(size);
    int *h_C = (int *)malloc(size);
    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    for (int i = 0; i < numElements; ++i) {
        h_A[i] = i;
        h_B[i] = 2 * i;
    }

    int *d_A = NULL;
    int *d_B = NULL;
    int *d_C = NULL;
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 blockDim(32, 32);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);

    matrixAdd<<<gridDim, blockDim>>>(d_A, d_B, d_C, width, height);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    printf("Matrix addition completed for %dx%d matrices. Sample results:\n", width, height);
    for (int i = 0; i < 5; ++i) {
        int idx = i * width + i;
        printf("  C[%d] = %d\n", idx, h_C[idx]);
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
