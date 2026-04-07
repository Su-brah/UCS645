CC = mpicc
CFLAGS = -O2 -Wall
RM = rm -f

.PHONY: all clean
all: daxpy_mpi mybcast_vs_mpi_bcast distributed_dot_product

daxpy_mpi: daxpy_mpi.c
	$(CC) $(CFLAGS) -o $@ $<

mybcast_vs_mpi_bcast: mybcast_vs_mpi_bcast.c
	$(CC) $(CFLAGS) -o $@ $<

distributed_dot_product: distributed_dot_product.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	$(RM) daxpy_mpi mybcast_vs_mpi_bcast distributed_dot_product
