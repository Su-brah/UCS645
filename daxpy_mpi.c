#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define VECTOR_SIZE (1 << 16)

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double a = 3.141592653589793;
    int N = VECTOR_SIZE;
    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    if (!counts || !displs) {
        fprintf(stderr, "Allocation failed for scatter metadata on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int base = N / size;
    int remainder = N % size;
    int local_n = base + (rank < remainder ? 1 : 0);

    int offset = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = base + (r < remainder ? 1 : 0);
        displs[r] = offset;
        offset += counts[r];
    }

    double *X = NULL;
    double *Y = NULL;
    double *X_serial = NULL;
    double *X_result = NULL;
    if (rank == 0) {
        X = malloc(N * sizeof(double));
        Y = malloc(N * sizeof(double));
        X_serial = malloc(N * sizeof(double));
        X_result = malloc(N * sizeof(double));
        if (!X || !Y || !X_serial || !X_result) {
            fprintf(stderr, "Allocation failed on rank 0.\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (int i = 0; i < N; i++) {
            X[i] = (double)i * 0.0001 + 1.0;
            Y[i] = (double)(N - i) * 0.0002 + 2.0;
            X_serial[i] = X[i];
        }
    }

    double *X_local = malloc(local_n * sizeof(double));
    double *Y_local = malloc(local_n * sizeof(double));
    if (!X_local || !Y_local) {
        fprintf(stderr, "Allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    MPI_Bcast(&a, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(X, counts, displs, MPI_DOUBLE, X_local, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(Y, counts, displs, MPI_DOUBLE, Y_local, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double parallel_start = MPI_Wtime();
    for (int i = 0; i < local_n; i++) {
        X_local[i] = a * X_local[i] + Y_local[i];
    }
    MPI_Gatherv(X_local, local_n, MPI_DOUBLE, X_result, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double parallel_end = MPI_Wtime();
    double parallel_time = parallel_end - parallel_start;

    double serial_time = 0.0;
    if (rank == 0) {
        double serial_start = MPI_Wtime();
        for (int i = 0; i < N; i++) {
            X_serial[i] = a * X_serial[i] + Y[i];
        }
        double serial_end = MPI_Wtime();
        serial_time = serial_end - serial_start;

        int mismatch = 0;
        for (int i = 0; i < N; i++) {
            if (X_result[i] != X_serial[i]) {
                mismatch = 1;
                break;
            }
        }

        printf("DAXPY MPI experiment\n");
        printf("Vector size: %d, MPI ranks: %d\n", N, size);
        printf("Serial DAXPY time: %f seconds\n", serial_time);
        printf("Parallel DAXPY time: %f seconds\n", parallel_time);
        if (parallel_time > 0.0) {
            printf("Speedup: %.4f\n", serial_time / parallel_time);
        }
        printf("Result check: %s\n", mismatch ? "FAILED" : "PASSED");
    }

    free(X_local);
    free(Y_local);
    if (rank == 0) {
        free(X);
        free(Y);
        free(X_serial);
        free(X_result);
        free(counts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}
