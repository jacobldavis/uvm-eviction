// Training steps of a stack of MLP blocks (the feed-forward half of a transformer layer), fp32 with Adam.
// The model is fixed; the batch (tokens per step) grows with the problem size, as when a larger batch or
// longer sequence is used. Allocations, in -p order:
//   0 weights, 1 gradients, 2 Adam first moment, 3 Adam second moment,
//   4 activations saved for backward, 5 backward workspace
// usage: ./mlptrain <problem size GB> -p <policy> [-s steps]; MLPTRAIN_STEPS sets the default (3)
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "accpol.h"

#define HIDDEN 2048
#define FFN (4 * HIDDEN)
#define LAYERS 12

#define CUBLAS_CHECK(x)                                                    \
    do {                                                                   \
        cublasStatus_t s = (x);                                            \
        if (s != CUBLAS_STATUS_SUCCESS) {                                  \
            fprintf(stderr, "cuBLAS error %d at line %d\n", s, __LINE__);  \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

static double now(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static unsigned blocks(size_t n)
{
    size_t b = (n + 255) / 256;
    return b > 65535 * 16 ? 65535 * 16 : (unsigned)b;
}

__global__ void fill_random(float *p, size_t n, unsigned seed, float scale)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2654435761u ^ seed * 40503u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = scale * ((h & 0xffffff) / 16777216.0f - 0.5f);
    }
}

__global__ void fill_zero(float *p, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = 0.0f;
}

__global__ void relu(float *a, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        a[i] = a[i] > 0.0f ? a[i] : 0.0f;
}

// gradient of relu, using the saved output as the mask
__global__ void relu_backward(float *da, const float *a, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (a[i] <= 0.0f)
            da[i] = 0.0f;
}

// mean squared error against a synthetic target: writes the output gradient, adds to the loss
__global__ void mse(const float *y, float *dy, size_t n, unsigned seed, float *loss)
{
    float sum = 0.0f;

    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2654435761u ^ seed * 40503u;
        float t = ((h >> 8) & 0xffff) / 65536.0f - 0.5f;
        float e = y[i] - t;
        dy[i] = 2.0f * e / n;
        sum += e * e;
    }
    atomicAdd(loss, sum / n);
}

__global__ void adam(float *w, const float *g, float *m, float *v, size_t n, float lr, float c1, float c2)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float gi = g[i];
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] -= lr * (mi / c1) / (sqrtf(vi / c2) + 1e-8f);
    }
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <problem size GB> -p <policy> [-s steps]\n", argv[0]);
        return 1;
    }
    double gb = atof(argv[1]);
    int steps = getenv("MLPTRAIN_STEPS") ? atoi(getenv("MLPTRAIN_STEPS")) : 3;
    for (int i = 2; i + 1 < argc; i++)
        if (strcmp(argv[i], "-s") == 0)
            steps = atoi(argv[i + 1]);

    // per layer: W1 is FFN x HIDDEN, W2 is HIDDEN x FFN (column-major)
    const size_t layer_params = 2 * (size_t)HIDDEN * FFN;
    const size_t params = LAYERS * layer_params;
    // per token: saved input and hidden of each layer plus the output; workspace holds two HIDDEN and one FFN column
    const size_t act_per_token = (LAYERS * (size_t)(HIDDEN + FFN) + HIDDEN) * sizeof(float);
    const size_t ws_per_token = (2 * (size_t)HIDDEN + FFN) * sizeof(float);
    const double model_bytes = 4.0 * params * sizeof(float);
    const double total = gb * 1024 * 1024 * 1024;

    if (total <= model_bytes + 64.0 * (act_per_token + ws_per_token)) {
        fprintf(stderr, "problem size must be more than %.2f GB\n", model_bytes / (1 << 30));
        return 1;
    }
    size_t tokens = (size_t)((total - model_bytes) / (act_per_token + ws_per_token)) / 64 * 64;
    size_t act_n = tokens * act_per_token / sizeof(float);
    size_t ws_n = tokens * ws_per_token / sizeof(float);

    printf("Problem size: %.2f GB, %d layers, hidden %d, %.1fM parameters, %zu tokens per step, %d steps\n", gb,
           LAYERS, HIDDEN, params / 1e6, tokens, steps);
    printf("weights, gradients, Adam m, Adam v %.2f GB each, activations %.2f GB, workspace %.2f GB\n",
           params * sizeof(float) / 1073741824.0, act_n * sizeof(float) / 1073741824.0,
           ws_n * sizeof(float) / 1073741824.0);

    float *w, *g, *m, *v, *act, *ws, *loss;
    CUDA_CHECK(cudaMallocManaged(&w, params * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&g, params * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&m, params * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&v, params * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&act, act_n * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws, ws_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&loss, sizeof(float)));

    AccessPolicy acp;
    acp.setAllocationPolicy((void **)&w, params * sizeof(float), 0, argc, argv);
    acp.setAllocationPolicy((void **)&g, params * sizeof(float), 1, argc, argv);
    acp.setAllocationPolicy((void **)&m, params * sizeof(float), 2, argc, argv);
    acp.setAllocationPolicy((void **)&v, params * sizeof(float), 3, argc, argv);
    acp.setAllocationPolicy((void **)&act, act_n * sizeof(float), 4, argc, argv);
    acp.setAllocationPolicy((void **)&ws, ws_n * sizeof(float), 5, argc, argv);

    // initialised on the GPU, as a framework would
    fill_random<<<blocks(params), 256>>>(w, params, 1, 0.04f);
    fill_zero<<<blocks(params), 256>>>(m, params);
    fill_zero<<<blocks(params), 256>>>(v, params);
    CUDA_CHECK(cudaDeviceSynchronize());

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;
    const size_t x_n = (size_t)HIDDEN * tokens, a_n = (size_t)FFN * tokens;
    // saved activations: x_0, a_0, x_1, a_1, ..., x_LAYERS
    float *x[LAYERS + 1], *a[LAYERS];
    for (int l = 0; l <= LAYERS; l++) {
        x[l] = act + l * (x_n + a_n);
        if (l < LAYERS)
            a[l] = x[l] + x_n;
    }
    float *dy = ws, *dx = ws + x_n, *da = ws + 2 * x_n;

    double t_start = now();
    for (int s = 0; s < steps; s++) {
        float step_loss;

        // the input batch, written by the GPU
        fill_random<<<blocks(x_n), 256>>>(x[0], x_n, 1000 + s, 1.0f);
        CUDA_CHECK(cudaMemset(loss, 0, sizeof(float)));

        for (int l = 0; l < LAYERS; l++) {
            float *w1 = w + l * layer_params, *w2 = w1 + (size_t)FFN * HIDDEN;
            // a = relu(W1 x), x' = W2 a
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, FFN, tokens, HIDDEN, &one, w1, FFN, x[l],
                                     HIDDEN, &zero, a[l], FFN));
            relu<<<blocks(a_n), 256>>>(a[l], a_n);
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, HIDDEN, tokens, FFN, &one, w2, HIDDEN, a[l],
                                     FFN, &zero, x[l + 1], HIDDEN));
        }
        mse<<<blocks(x_n), 256>>>(x[LAYERS], dy, x_n, 2000 + s, loss);

        for (int l = LAYERS - 1; l >= 0; l--) {
            float *w1 = w + l * layer_params, *w2 = w1 + (size_t)FFN * HIDDEN;
            float *g1 = g + l * layer_params, *g2 = g1 + (size_t)FFN * HIDDEN;
            float *t;
            // dW2 = dy a^T, da = W2^T dy masked by relu, dW1 = da x^T, dx = W1^T da
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, HIDDEN, FFN, tokens, &one, dy, HIDDEN, a[l],
                                     FFN, &zero, g2, HIDDEN));
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, FFN, tokens, HIDDEN, &one, w2, HIDDEN, dy,
                                     HIDDEN, &zero, da, FFN));
            relu_backward<<<blocks(a_n), 256>>>(da, a[l], a_n);
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, FFN, HIDDEN, tokens, &one, da, FFN, x[l],
                                     HIDDEN, &zero, g1, FFN));
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, HIDDEN, tokens, FFN, &one, w1, FFN, da, FFN,
                                     &zero, dx, HIDDEN));
            t = dy;
            dy = dx;
            dx = t;
        }

        adam<<<blocks(params), 256>>>(w, g, m, v, params, 1e-4f, 1.0f - powf(0.9f, s + 1),
                                      1.0f - powf(0.999f, s + 1));
        CUDA_CHECK(cudaMemcpy(&step_loss, loss, sizeof(float), cudaMemcpyDeviceToHost));
        printf("step %d loss %f\n", s, step_loss);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double t_end = now();

    fprintf(stdout, "GPU Runtime: %0.6lfs\n", t_end - t_start);
    cublasDestroy(handle);
    return 0;
}
