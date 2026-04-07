#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define BROADCAST_COUNT 10000000

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double *buffer = malloc(BROADCAST_COUNT * sizeof(double));
    if (!buffer) {
        fprintf(stderr, "Rank %d: failed to allocate buffer.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (rank == 0) {
        for (int i = 0; i < BROADCAST_COUNT; i++) {
            buffer[i] = i * 1.0;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double mybcast_start = MPI_Wtime();
    if (rank == 0) {
        for (int target = 1; target < size; target++) {
            MPI_Send(buffer, BROADCAST_COUNT, MPI_DOUBLE, target, 0, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(buffer, BROADCAST_COUNT, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double mybcast_end = MPI_Wtime();
    double mybcast_time = mybcast_end - mybcast_start;

    if (rank == 0) {
        for (int i = 0; i < BROADCAST_COUNT; i++) {
            buffer[i] = i * 2.0;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double mpi_bcast_start = MPI_Wtime();
    MPI_Bcast(buffer, BROADCAST_COUNT, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double mpi_bcast_end = MPI_Wtime();
    double mpi_bcast_time = mpi_bcast_end - mpi_bcast_start;

    if (rank == 0) {
        printf("Broadcast Race: MyBcast vs MPI_Bcast\n");
        printf("Array size: %d doubles (~%.2f MB)\n", BROADCAST_COUNT, BROADCAST_COUNT * sizeof(double) / (1024.0 * 1024.0));
        printf("MPI ranks: %d\n", size);
        printf("MyBcast time: %f seconds\n", mybcast_time);
        printf("MPI_Bcast time: %f seconds\n", mpi_bcast_time);
        if (mpi_bcast_time > 0.0) {
            printf("MPI_Bcast / MyBcast ratio: %.4f\n", mybcast_time / mpi_bcast_time);
        }
    }

    free(buffer);
    MPI_Finalize();
    return 0;
}
