#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include "cublas_v2.h"

#define PRINT_STATUS 0

#define N 4096
#define K 4096
#define M 4096
#define WARMUP_RUNS_COUNT 100
#define TEST_RUNS_COUNT 10
#define THREADS_PER_BLOCK_NAIVE 256

#define BN 32
#define BK 32
#define BM 32

#define TN 8
#define TM 8

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error in %s:%d: %d\n", __FILE__, __LINE__, status); \
        exit(EXIT_FAILURE); \
    } \
}

__global__ void naive_matmul_k(float* a, float* b, float* c, int n, int k, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= n * m) {
        return;
    }

    int row_idx = idx / m;
    int col_idx = idx % m;

    float tmp = 0;

    for (int i = 0; i < k; i++) {
        tmp += a[k * row_idx + i] * b[m * i + col_idx];
    }

    c[idx] = tmp;
}

__global__ void matmul_block2d_k(float* a, float* b, float* c, int n, int k, int m) {
    int block_count = k / BK;
    
    int block_c_row = blockIdx.x;
    int block_c_column = blockIdx.y;

    int thread_c_row = threadIdx.x;
    int thread_c_column = threadIdx.y;

    __shared__ float a_s[BN * BK];
    __shared__ float b_s[BK * BM];

    a += block_c_row * BN * K;
    b += block_c_column * BM;
    c += block_c_row * BN * K + block_c_column * BM;

    int threads_per_block = blockDim.x * blockDim.y;

    int smem_a_load_per_thread = BN * BK / threads_per_block;
    int smem_a_load_idx_start =  (threadIdx.x * blockDim.x + threadIdx.y) * smem_a_load_per_thread;

    int smem_b_load_per_thread = BK * BM / threads_per_block;
    int smem_b_load_idx_start =  (threadIdx.x * blockDim.x + threadIdx.y) * smem_b_load_per_thread;

    float thread_results[TN * TM] = {0.0f};

    float reg_a[TN] = {0.0f};
    float reg_b[TM] = {0.0f};

    for (int block_k_idx = 0; block_k_idx < block_count; block_k_idx++){
        // fill smem a
        for (int i = 0; i < smem_a_load_per_thread; i++) {
            uint tmp = smem_a_load_idx_start + i;
            a_s[tmp] = a[tmp % BK + (tmp / BK) * k];
        } 

        // fill smem b
        for (int i = 0; i < smem_b_load_per_thread; i++) {
            uint tmp = smem_b_load_idx_start + i;
            b_s[tmp] = b[tmp % BM + (tmp / BM) * m];
        } 

        __syncthreads();

        // move general pointers
        a += BK;
        b += BK * N;

        for (int i = 0; i < BK; i++) {
            // fill reg a
            for (int j = 0; j < TN; j ++) {
                reg_a[j] = a_s[(thread_c_row * TN + j) * BK + i];
            }

            // fill reg b
            for (int j = 0; j < TM; j ++) {
                reg_b[j] = b_s[thread_c_column * TM + j + i * BM];
            }

            // partial comp
            for (int idx_a = 0; idx_a < TN; idx_a++) {
                for (int idx_b = 0; idx_b < TM; idx_b++) {
                    thread_results[idx_a * TM + idx_b] += reg_a[idx_a] + reg_b[idx_b];
                }
            }
        }

        __syncthreads();
    }

    // write out results from thread_results
    for (int idx_a = 0; idx_a < TN; idx_a++) {
        for (int idx_b = 0; idx_b < TM; idx_b++) {
            c[(thread_c_row * TN + idx_a)* m + thread_c_column * TM + idx_b] = thread_results[idx_a * TM + idx_b];
        }
    }
}


void rand_init_matrix(float* a, int m, int n){
    for (int i=0; i<m;i++) {
        for(int j =0; j<n;j++) {
            a[i * n + j] = (float)rand() / RAND_MAX;
        }
    }
}

// void fixed_init_matrix(float* a, int m, int n){
//     a[0] = 1;
//     a[1] = 2;
//     a[2] = 3;
//     a[3] = 4;
// }

void run_gpu_test_naive(float *d_a, float *d_b, float *d_c) {
    int numBlocks = (N * M + THREADS_PER_BLOCK_NAIVE - 1) / THREADS_PER_BLOCK_NAIVE;
    naive_matmul_k<<<numBlocks, THREADS_PER_BLOCK_NAIVE>>>(d_a, d_b, d_c, N, K, M);
    cudaDeviceSynchronize();
}

void run_gpu_test_block2d(float *d_a, float *d_b, float *d_c) {
    dim3 grid_dim(N/BN, M/BM);
    dim3 block_dim(BN/TN, BM/TM);
    naive_matmul_k<<<grid_dim, block_dim>>>(d_a, d_b, d_c, N, K, M);
    cudaDeviceSynchronize();
}

void cublass_test(cublasHandle_t cublass_handle, float *d_a, float *d_b, float *d_c) {
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublass_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_b, N, d_a, K, &beta, d_c, N));
}

void print_matrix(float *a, int n, int m) {
    if (PRINT_STATUS == 0) {
        return;
    }
    printf("\n");
    for (int i=0; i<n;i++) {
        for(int j =0; j<m;j++) {
            printf("%f ", a[i * m + j]);
        }
        printf("\n");
    }
    printf("\n");
}

int check_same_matrix(float *a, float *b, int size) {
    for (int i = 0; i < size; i ++) {
        if (fabs((a[i] - b[i]) / fmin(a[i], b[i])) > 1e-5f) {
            printf("cublass:%f, other:%f\n", a[i], b[i]);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    srand(time(NULL));

    // alloc host mem
    float *h_a = (float*)malloc(N * K * sizeof(float));
    float *h_b = (float*)malloc(K * M * sizeof(float));
    float *h_c_cublass = (float*)malloc(N * M * sizeof(float));
    float *h_c_naive = (float*)malloc(N * M * sizeof(float));
    float *h_c_block2d = (float*)malloc(N * M * sizeof(float));

    float *d_a, *d_b, *d_c;

    cublasHandle_t cublass_handle;
    CHECK_CUBLAS(cublasCreate(&cublass_handle));

    rand_init_matrix(h_a, N, K);
    rand_init_matrix(h_b, K, M);

    print_matrix(h_a, N, K);

    print_matrix(h_b, K, M);

    // alloc device mem
    CHECK_CUDA(cudaMalloc(&d_a, N * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, K * M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_c, N * M * sizeof(float)));
    
    cudaMemcpy(d_a, h_a, N * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, K * M * sizeof(float), cudaMemcpyHostToDevice);

    // warm up gpu
    for(int i=0; i < WARMUP_RUNS_COUNT; i++) {
        cublass_test(cublass_handle, d_a, d_b, d_c); 
    }

    printf("Results:\n");
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // test gpu cublass
    cudaEventRecord(start);
    for(int i=0; i < TEST_RUNS_COUNT; i++) {
        cublass_test(cublass_handle, d_a, d_b, d_c); 
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(h_c_cublass, d_c, N * M * sizeof(float), cudaMemcpyDeviceToHost);    
    print_matrix(h_c_cublass, N, M);

    float time_cublass = 0;
    cudaEventElapsedTime(&time_cublass, start, stop);

    

    // test gpu naive
    cudaEventRecord(start);
    for(int i=0; i < TEST_RUNS_COUNT; i++) {
        run_gpu_test_naive(d_a, d_b, d_c); 
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(h_c_naive, d_c, N * M * sizeof(float), cudaMemcpyDeviceToHost);  
    int naive_same_cublass = check_same_matrix(h_c_cublass, h_c_naive, N * M);
    if (naive_same_cublass == 1)
        printf("Correct, same as cublass\n");
    else
        printf("Incrorrect, differes from cublass\n");
    print_matrix(h_c_naive, N, M);

    float time_naive = 0;
    cudaEventElapsedTime(&time_naive, start, stop);

    // test gpu bock2d
    cudaEventRecord(start);
    for(int i=0; i < TEST_RUNS_COUNT; i++) {
        run_gpu_test_block2d(d_a, d_b, d_c); 
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(h_c_block2d, d_c, N * M * sizeof(float), cudaMemcpyDeviceToHost);  
    int block2d_same_cublass = check_same_matrix(h_c_cublass, h_c_block2d, N * M);
    if (block2d_same_cublass == 1)
        printf("Correct, same as cublass\n");
    else
        printf("Incrorrect, differes from cublass\n");
    print_matrix(h_c_block2d, N, M);  

    float time_block2d = 0;
    cudaEventElapsedTime(&time_block2d, start, stop);

    // printing results
    printf("GPU cuBlas time: %f ms, 1.0\n", time_cublass/TEST_RUNS_COUNT);
    printf("GPU Naive time: %f ms, %.2f\n", time_naive/TEST_RUNS_COUNT, time_cublass/time_naive);
    printf("GPU Block2D time: %f ms, %.2f\n", time_block2d/TEST_RUNS_COUNT, time_cublass/time_block2d);

    free(h_a);
    free(h_b);
    free(h_c_cublass);
    free(h_c_naive);
    free(h_c_block2d);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return 0;
}