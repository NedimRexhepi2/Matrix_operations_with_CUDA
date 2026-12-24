#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define TILE_DIM 16

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Single-threaded CPU matrix multiplication (i-k-j loop order)
void matmul_cpu(const float* A, const float* B, float* C, int M, int N, int K) {
    const size_t sM = static_cast<size_t>(M);
    const size_t sN = static_cast<size_t>(N);
    const size_t sK = static_cast<size_t>(K);

    for (size_t i = 0; i < sM; ++i) {
        for (size_t j = 0; j < sN; ++j) {
            C[i * sN + j] = 0.0f;
        }
        for (size_t k = 0; k < sK; ++k) {
            float a_ik = A[i * sK + k];
            for (size_t j = 0; j < sN; ++j) {
                C[i * sN + j] += a_ik * B[k * sN + j];
            }
        }
    }
}

// CUDA kernel: shared memory + 2x2 register tiling
__global__ void matmul_tiled_reg2x2(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int N, int K) {
    constexpr int REG_T = 2;
    constexpr int BLOCK_OUT = TILE_DIM * REG_T; // 32

    __shared__ float As[TILE_DIM][BLOCK_OUT];

    __shared__ float Bs[TILE_DIM][BLOCK_OUT];

    int tx = threadIdx.x;        // 0..15
    int ty = threadIdx.y;        // 0..15
    int tid = ty * TILE_DIM + tx; // 0..255

    int out_row_base = blockIdx.y * BLOCK_OUT + ty * REG_T;
    int out_col_base = blockIdx.x * BLOCK_OUT + tx * REG_T;

    float c_reg[REG_T][REG_T] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;
    for (int t = 0; t < num_tiles; ++t) {
        int k_base = t * TILE_DIM;

        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int a_r = idx / BLOCK_OUT;
            int a_c = idx % BLOCK_OUT;
            int g_row = blockIdx.y * BLOCK_OUT + a_r;
            int g_col = k_base + a_c;
            As[a_r][a_c] = (g_row < M && g_col < K)
                                 ? A[static_cast<size_t>(g_row) * K + g_col]
                                 : 0.0f;
        }

        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int b_r = idx / BLOCK_OUT;
            int b_c = idx % BLOCK_OUT;
            int g_row = k_base + b_r;
            int g_col = blockIdx.x * BLOCK_OUT + b_c;
            Bs[b_r][b_c] = (g_row < K && g_col < N)
                                 ? B[static_cast<size_t>(g_row) * N + g_col]
                                 : 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE_DIM; ++k) {
            float a0 = As[ty * REG_T + 0][k];
            float a1 = As[ty * REG_T + 1][k];
            float b0 = Bs[k][tx * REG_T + 0];
            float b1 = Bs[k][tx * REG_T + 1];

            c_reg[0][0] += a0 * b0;
            c_reg[0][1] += a0 * b1;
            c_reg[1][0] += a1 * b0;
            c_reg[1][1] += a1 * b1;
        }

        __syncthreads();
    }

    for (int r = 0; r < REG_T; ++r) {
        for (int c = 0; c < REG_T; ++c) {
            int gr = out_row_base + r;
            int gc = out_col_base + c;
            if (gr < M && gc < N) {
                C[static_cast<size_t>(gr) * N + gc] = c_reg[r][c];
            }
        }
    }
}

void run_benchmark(int size, int cpu_iters, int gpu_iters, cudaEvent_t start, cudaEvent_t stop) {
    const int M = size, N = size, K = size;
    const size_t elems_A = static_cast<size_t>(M) * K;
    const size_t elems_B = static_cast<size_t>(K) * N;
    const size_t elems_C = static_cast<size_t>(M) * N;

    const size_t bytes_A = elems_A * sizeof(float);
    const size_t bytes_B = elems_B * sizeof(float);
    const size_t bytes_C = elems_C * sizeof(float);

    std::vector<float> h_A(elems_A), h_B(elems_B), h_C_cpu(elems_C), h_C_gpu(elems_C);
    for (size_t i = 0; i < elems_A; ++i) {
        int val = static_cast<int>(i % 11ULL) - 5;
        h_A[i] = 0.01f * static_cast<float>(val);
    }
    for (size_t i = 0; i < elems_B; ++i) {
        int val = static_cast<int>(i % 7ULL) - 3;
        h_B[i] = 0.01f * static_cast<float>(val);
    }

    // 1. CPU baseline
    auto cpu_start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < cpu_iters; ++i) {
        matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double ms_cpu = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count() / cpu_iters;

    // 2. GPU setup & execution
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    dim3 block_gpu(16, 16);
    dim3 grid_gpu((N + 31) / 32, (M + 31) / 32);

    // Warm-up
    matmul_tiled_reg2x2<<<grid_gpu, block_gpu>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < gpu_iters; ++i) {
        matmul_tiled_reg2x2<<<grid_gpu, block_gpu>>>(d_A, d_B, d_C, M, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_gpu_raw = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_gpu_raw, start, stop));
    double ms_gpu = static_cast<double>(ms_gpu_raw) / gpu_iters;

    CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (size_t i = 0; i < elems_C; ++i) {
        double diff = std::fabs(static_cast<double>(h_C_cpu[i]) - static_cast<double>(h_C_gpu[i]));
        if (diff > max_err) max_err = diff;
    }

    double flops = 2.0 * static_cast<double>(M) * N * K;
    double gflops_cpu = (flops / (ms_cpu * 1e-3)) / 1e9;
    double gflops_gpu = (flops / (ms_gpu * 1e-3)) / 1e9;

    std::printf("=== Matrix Size: %d x %d ===\n", size, size);
    std::printf("  CPU: %.3f ms (%.2f GFLOP/s)\n", ms_cpu, gflops_cpu);
    std::printf("  GPU: %.3f ms (%.2f GFLOP/s)\n", ms_gpu, gflops_gpu);
    std::printf("  Speedup: %.2fx | Max diff: %.2e\n\n", ms_cpu / ms_gpu, max_err);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::fprintf(stderr, "No CUDA GPU detected.\n");
        return EXIT_FAILURE;
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    run_benchmark(1024, 3, 10, start, stop);
    run_benchmark(2048, 2, 10, start, stop);
    run_benchmark(4096, 1, 10, start, stop);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}