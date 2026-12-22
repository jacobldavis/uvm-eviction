// PageRank by power iteration with cuSPARSE CSR SpMV on a real graph (binary CSR from mtx2csr)
// Usage: pagerank.exe <graph.bin> <iterations> -p <policies>
// Allocations: 0 column indices, 1 values, 2 row offsets, 3 x, 4 y
#include <cuda.h>
#include <cusparse.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <chrono>
#include "accpol.h"

#define DAMPING 0.85f

#define CHECK_CUDA(func)                                                 \
{                                                                       \
    cudaError_t status = (func);                                        \
    if (status != cudaSuccess) {                                        \
        printf("CUDA API failed at line %d with error: %s (%d)\n",      \
               __LINE__, cudaGetErrorString(status), status);           \
        return EXIT_FAILURE;                                            \
    }                                                                   \
}

#define CHECK_CUSPARSE(func)                                             \
{                                                                       \
    cusparseStatus_t status = (func);                                   \
    if (status != CUSPARSE_STATUS_SUCCESS) {                             \
        printf("CUSPARSE API failed at line %d with error: %s (%d)\n",   \
               __LINE__, cusparseGetErrorString(status), status);        \
        return EXIT_FAILURE;                                            \
    }                                                                   \
}

__global__ void teleport(float *y, int64_t n, float add)
{
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] += add;
}

int main(int argc, char *argv[])
{
    int64_t n, nnz;
    int *col, *rowptr;
    float *val, *x, *y;
    int iters;
    FILE *f;

    if (argc < 3) {
        fprintf(stderr, "Usage: %s <graph.bin> <iterations> -p <policies>\n", argv[0]);
        return 1;
    }
    iters = atoi(argv[2]);
    f = fopen(argv[1], "rb");
    if (!f || fread(&n, sizeof(n), 1, f) != 1 || fread(&nnz, sizeof(nnz), 1, f) != 1) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    printf("Graph: %ld vertices, %ld edges\n", n, nnz);
    printf("Problem size: %.2f GB\n", (nnz * 8.0 + (n + 1) * 4.0 + n * 8.0) / (1024. * 1024. * 1024.));

    CHECK_CUDA(cudaMallocManaged((void **)&col, nnz * sizeof(int), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&val, nnz * sizeof(float), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&rowptr, (n + 1) * sizeof(int), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&x, n * sizeof(float), cudaMemAttachGlobal));
    CHECK_CUDA(cudaMallocManaged((void **)&y, n * sizeof(float), cudaMemAttachGlobal));
    if (fread(rowptr, sizeof(int), n + 1, f) != (size_t)(n + 1) || fread(col, sizeof(int), nnz, f) != (size_t)nnz) {
        fprintf(stderr, "short read on %s\n", argv[1]);
        return 1;
    }
    fclose(f);

    //column-normalized: each edge weighs 1/out-degree of its source column
    {
        int *deg = (int *)calloc(n, sizeof(int));
        for (int64_t e = 0; e < nnz; e++)
            deg[col[e]]++;
        for (int64_t e = 0; e < nnz; e++)
            val[e] = 1.0f / deg[col[e]];
        free(deg);
    }
    for (int64_t i = 0; i < n; i++) {
        x[i] = 1.0f / n;
        y[i] = 0.0f;
    }

    //total time counts placement too (cudaMemcpy for 'd', prefetch for 'p')
    auto placed = std::chrono::steady_clock::now();
    AccessPolicy acp;
    acp.setAllocationPolicy((void **)&col, nnz * sizeof(int), 0, argc, argv);
    acp.setAllocationPolicy((void **)&val, nnz * sizeof(float), 1, argc, argv);
    acp.setAllocationPolicy((void **)&rowptr, (n + 1) * sizeof(int), 2, argc, argv);
    acp.setAllocationPolicy((void **)&x, n * sizeof(float), 3, argc, argv);
    acp.setAllocationPolicy((void **)&y, n * sizeof(float), 4, argc, argv);

    cusparseHandle_t handle;
    cusparseSpMatDescr_t mat;
    cusparseDnVecDescr_t vx, vy;
    void *buffer = NULL;
    size_t buffer_size = 0;
    float alpha = DAMPING, beta = 0.0f;

    CHECK_CUSPARSE(cusparseCreate(&handle));
    CHECK_CUSPARSE(cusparseCreateCsr(&mat, n, n, nnz, rowptr, col, val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vx, n, x, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vy, n, y, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy,
                                           CUDA_R_32F, CUSPARSE_SPMV_CSR_ALG1, &buffer_size));
    //small, so not part of the placement
    CHECK_CUDA(cudaMalloc(&buffer, buffer_size + 1));

    auto begin = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; it++) {
        CHECK_CUSPARSE(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy,
                                    CUDA_R_32F, CUSPARSE_SPMV_CSR_ALG1, buffer));
        teleport<<<(n + 255) / 256, 256>>>(y, n, (1.0f - DAMPING) / n);
        //next iteration reads what this one wrote
        cusparseDnVecDescr_t t = vx; vx = vy; vy = t;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    printf("GPU Runtime: %0.6lfs\n", secs);
    printf("Total Runtime: %0.6lfs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - placed).count());

    //rank sum (about 1 minus what dangling vertices lose)
    {
        float *r;
        double sum = 0;
        CHECK_CUSPARSE(cusparseDnVecGetValues(vx, (void **)&r));
        float *h = (float *)malloc(n * sizeof(float));
        CHECK_CUDA(cudaMemcpy(h, r, n * sizeof(float), cudaMemcpyDefault));
        for (int64_t i = 0; i < n; i++)
            sum += h[i];
        printf("Rank sum after %d iterations: %f\n", iters, sum);
        free(h);
    }

    CHECK_CUSPARSE(cusparseDestroySpMat(mat));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vx));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vy));
    CHECK_CUSPARSE(cusparseDestroy(handle));
    cudaFree(buffer);
    acp.freeMemPressure();
    return 0;
}
