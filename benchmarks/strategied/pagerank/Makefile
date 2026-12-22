pagerank.exe: pagerank.cu accpol.h
	nvcc -O3 -gencode arch=compute_70,code=sm_70 pagerank.cu -o pagerank.exe -lcusparse
