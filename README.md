# UCS645: Parallel and Distributed Computing
**Student Name:** Subhendu Sharma  
**Roll Number:** 102303013  

---

## Repository Overview
This repository contains the lab assignments and project work for the course **UCS645**. Each lab is organized into separate branches. Please go into the specific branch for each assignment for example lab1(branch) -> Lab assignment 1.
The main branch is clean.

---

## CUDA Lab: Device Query, Reduction, and Matrix Addition
This folder contains CUDA implementations for device inspection, parallel array reduction, and matrix addition.

### Files
- `device_query.cu` — Queries GPU properties using `cudaGetDeviceProperties`.
- `cuda_sum_reduction.cu` — Reduces a single-precision float array using a parallel CUDA reduction kernel.
- `matrix_add.cu` — Adds two large integer matrices element-wise using a 2D CUDA grid.
- `Makefile` — Builds the CUDA programs with `nvcc`.

### Build Instructions
From the `UCS645` folder:

```bash
make
```

If `make` is not available, compile manually:

```bash
nvcc -O2 -o device_query device_query.cu
nvcc -O2 -o cuda_sum_reduction cuda_sum_reduction.cu
nvcc -O2 -o matrix_add matrix_add.cu
```

### Run Instructions
```bash
./device_query
./cuda_sum_reduction
./matrix_add
```

### Report Answers
#### Question A
1. Architecture and compute capability: run `./device_query` to print the GPU architecture and compute capability for the local device.
2. Maximum block dimensions: the program prints `maxThreadsDim` in x, y, and z.
3. Maximum number of threads when using 1D grid and block: `65535 * 512 = 33,553,920` threads.
4. Programmers may choose not to launch the maximum number of threads if the problem size is smaller, if resource usage (registers/shared memory) limits occupancy, or if launching too many threads creates unnecessary scheduling overhead.
5. Limits on launching the maximum number of threads include available global memory, shared memory per block, register usage, maximum block/grid dimensions, thread block size limits, and the number of available multiprocessors.
6. Shared memory is on-chip memory that is shared by threads within a block. It is fast and useful for data reuse and reductions. The actual amount is printed by `device_query` as `sharedMemPerBlock`.
7. Global memory is device DRAM accessible to all threads and blocks. Its size is printed by `device_query` as `totalGlobalMem`.
8. Constant memory is a read-only cacheable memory space for values that do not change during kernel execution. Its available size is printed by `device_query` as `totalConstMem`.
9. Warp size is the number of threads that execute in lockstep on an NVIDIA GPU. It is printed by `device_query` as `warpSize`. A typical value is 32.
10. Double precision support depends on the GPU architecture; `device_query` reports device capabilities, and many modern NVIDIA GPUs support double precision if their compute capability is high enough.

#### Question B
This program performs the following steps:
1. Allocate device memory for the input array.
2. Copy host memory to device using `cudaMemcpy`.
3. Initialize block and grid dimensions with a 1D launch.
4. Invoke a reduction kernel that computes partial block sums.
5. Copy partial results from device to host.
6. Free device memory.
7. The CUDA kernel uses shared memory and a tree-based reduction inside each block to compute the sum.

#### Question C
For the matrix addition kernel:
1. Floating-point operations performed: Each matrix element addition is one operation. For a `WIDTH x HEIGHT` matrix, total FLOPs = `WIDTH * HEIGHT`.
2. Global memory reads: Each thread reads two integers, one from matrix A and one from matrix B, so total global reads = `2 * WIDTH * HEIGHT`.
3. Global memory writes: Each thread writes one integer result to matrix C, so total global writes = `WIDTH * HEIGHT`.

---

## Notes
- This environment currently does not have `nvcc` installed, so compilation and execution must be performed on a CUDA-capable machine with the NVIDIA CUDA toolkit.
- The code is ready to run once the CUDA toolkit is available locally.


