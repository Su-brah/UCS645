# UCS645: Parallel and Distributed Computing
**Student Name:** Subhendu Sharma  
**Roll Number:** 102303013  

---

## Repository Overview
This repository contains the lab assignments and project work for the course **UCS645**. Each lab is organized into separate branches. Please go into the specific branch for each assignment for example lab1(branch) -> Lab assignment 1.
The main branch is clean.

## Current Lab Exercises
This branch includes three MPI-based programs and a `Makefile` for building them.

### Files
- `daxpy_mpi.c`: MPI implementation of the DAXPY loop, plus a serial baseline on rank 0 to measure speedup.
- `mybcast_vs_mpi_bcast.c`: Compares a manual point-to-point broadcast (`MyBcast`) with `MPI_Bcast` using a 10 million double array.
- `distributed_dot_product.c`: Computes the dot product of two large vectors with `MPI_Bcast` for the multiplier and `MPI_Reduce` for the final result.
- `Makefile`: Builds all three programs and supports `clean`.

### Build Instructions
From the `UCS645` folder:

```bash
make
```

This creates:
- `daxpy_mpi`
- `mybcast_vs_mpi_bcast`
- `distributed_dot_product`

### Run Instructions
Use `mpirun` or `mpiexec` with the desired number of processes.

#### Question 1: DAXPY
```bash
mpirun -np 4 ./daxpy_mpi
```

#### Question 2: Broadcast Race
```bash
mpirun -np 16 ./mybcast_vs_mpi_bcast
```

#### Question 3: Distributed Dot Product
```bash
mpirun -np 8 ./distributed_dot_product 1.5
```

### Report Notes
For each program, record the measured times and compare the results:
- Question 1: serial vs parallel DAXPY time and speedup.
- Question 2: `MyBcast` vs `MPI_Bcast` for 2, 4, 8, and 16 processes.
- Question 3: total runtime for 1, 2, 4, and 8 processes and expected parallel speedup.

## Notes
- `MPI_Wtime()` is used in all programs to measure elapsed time.
- The broadcast example explicitly demonstrates the difference between a linear send loop and a tree-optimized collective.
- The dot-product example uses generated local data so the full 500 million element vectors are not stored on a single process.

