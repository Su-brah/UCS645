#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define TOTAL_VECTOR_ELEMENTS 500000000LL

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double multiplier = 2.0;
    if (rank == 0) {
        if (argc > 1) {
            multiplier = strtod(argv[1], NULL);
        } else {
            printf("No multiplier provided. Using default multiplier = %.2f\n", multiplier);
        }
    }

    MPI_Bcast(&multiplier, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    long long base = TOTAL_VECTOR_ELEMENTS / size;
    long long remainder = TOTAL_VECTOR_ELEMENTS % size;
    long long local_n = base + (rank < remainder ? 1 : 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    double local_dot = 0.0;
    double a_value = 1.0;
    double b_value = 2.0 * multiplier;
    for (long long i = 0; i < local_n; i++) {
        local_dot += a_value * b_value;
    }

    double global_dot = 0.0;
    MPI_Reduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();
    double total_time = end_time - start_time;

    if (rank == 0) {
        printf("Distributed Dot Product\n");
        printf("Total elements: %lld\n", TOTAL_VECTOR_ELEMENTS);
        printf("MPI ranks: %d\n", size);
        printf("Multiplier: %.6f\n", multiplier);
        printf("Final dot product: %.6f\n", global_dot);
        printf("Total elapsed time: %f seconds\n", total_time);
    }

    MPI_Finalize();
    return 0;
}
