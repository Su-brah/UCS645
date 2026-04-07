NVCC = nvcc
CFLAGS = -O2

.PHONY: all clean
all: device_query cuda_sum_reduction matrix_add

device_query: device_query.cu
	$(NVCC) $(CFLAGS) -o $@ $<

cuda_sum_reduction: cuda_sum_reduction.cu
	$(NVCC) $(CFLAGS) -o $@ $<

matrix_add: matrix_add.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f device_query cuda_sum_reduction matrix_add
