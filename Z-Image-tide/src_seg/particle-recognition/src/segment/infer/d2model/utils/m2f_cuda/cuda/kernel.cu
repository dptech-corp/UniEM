#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "kernel.h"

// 核函数1：中心点累加
__global__ void add_centers_kernel(
    double* T,
    const int* meds,
    int num_meds,
    int width
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_meds) {
        const int x = meds[2*idx];
        const int y = meds[2*idx + 1];
        atomicAdd(&T[x*width + y], 1.0);
    }
}

// 核函数2：邻居均值计算
__global__ void update_neighbors_kernel(
    double* T,
    const int* neighbors,
    const bool* isneighbor,
    int N,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double sum = 0.0;
        //int valid = 0;
        for (int i=0; i<9; ++i) {
            const int x = neighbors[0 + N*i + idx];
            const int y = neighbors[1*(9*N) + N*i + idx]; 
            sum += T[x*width + y] * isneighbor[N*i + idx];
            //valid++;
        }
        const int x = neighbors[0 + idx];
        const int y = neighbors[1*(9*N)+ idx]; 
        // Sync here
        __syncthreads();
        //if (valid > 0) {
        //    T[x*width + y] = sum / valid; 
        //}
        T[x*width + y] = sum / 9; // / valid; 
        // Sync here
        __syncthreads();
    }
}