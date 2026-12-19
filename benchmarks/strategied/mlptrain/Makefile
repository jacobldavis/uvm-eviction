CUDA_TOOLKIT := $(shell dirname $$(command -v nvcc))/..
INC          := -I$(CUDA_TOOLKIT)/include

all: mlptrain

mlptrain: mlptrain.cu accpol.h
	nvcc $(INC) mlptrain.cu -o mlptrain -O3 -lcublas -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90,code=sm_90

clean:
	rm -f mlptrain

.PHONY: clean all
