#ifndef EXTEND_CENTERS_KERNEL_H 
#define EXTEND_CENTERS_KERNEL_H

#include <cuda_runtime.h>    
#include <torch/extension.h> 

extern "C" {

// 核函数1：中心点累加
__global__ void add_centers_kernel(
    double* T,          // 输入输出张量指针
    const int* meds,    // 中心坐标数组指针
    int num_meds,       // 中心点数量
    int width           // 图像宽度（用于计算内存偏移）
);

// 核函数2：邻居均值计算
__global__ void update_neighbors_kernel(
    double* T,          // 输入输出张量指针
    const int* neighbors, // 邻居坐标数组指针
    const bool* isneighbor, // 邻居有效性标志指针
    int N,              // 总像素数
    int width,          // 图像宽度
    int height          // 图像高度
);

} // extern "C"

#endif // EXTEND_CENTERS_KERNEL_H