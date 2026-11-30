MPICC  = mpicc
MPICXX = mpicxx
NVCC   = nvcc

CFLAGS   = -O3 -Wall
NVFLAGS  = -O3 -arch=sm_70 -ccbin $(MPICXX)
LDFLAGS  = -lm
CU_LIBS  = -lcublas

all: nmf_cpu nmf_cuda

nmf_cpu: nmf_cpu.c clockcycle.h
	$(MPICC) $(CFLAGS) nmf_cpu.c -o nmf_cpu $(LDFLAGS)

nmf_cuda: nmf_cuda.cu clockcycle.h
	$(NVCC) $(NVFLAGS) nmf_cuda.cu -o nmf_cuda $(CU_LIBS)

clean:
	rm -f nmf_cpu nmf_cuda *.bin