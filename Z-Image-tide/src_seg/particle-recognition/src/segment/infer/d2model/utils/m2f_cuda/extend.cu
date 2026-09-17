#include <torch/extension.h>
#include "cuda/kernel.h"

void run_iterations(
    torch::Tensor T,  // [X+1, Y+1]
    torch::Tensor meds, // [Nc, 2]
    torch::Tensor neighbors, // [2, 9, Nm]
    torch::Tensor isneighbor, // [9, Nm]
    int n_iter
) {
    // 获取GPU指针
    double* T_ptr = T.data_ptr<double>();
    const int* meds_ptr = meds.data_ptr<int>();
    const int* neighbors_ptr = neighbors.data_ptr<int>();
    const bool* isneighbor_ptr = isneighbor.data_ptr<bool>();
    
    // 获取维度信息
    const int width = T.size(1);
    const int height = T.size(0);
    const int num_meds = meds.size(0); // Nc
    const int N = neighbors.size(2);

    // 核函数配置
    const int block = 256;
    const dim3 grid_meds((num_meds + block -1)/block);
    const dim3 grid_pixels((N + block -1)/block);

    for (int i=0; i<n_iter; ++i) {
        add_centers_kernel<<<grid_meds, block>>>(
            T_ptr, meds_ptr, num_meds, width
        );
        update_neighbors_kernel<<<grid_pixels, block>>>(
            T_ptr, neighbors_ptr, isneighbor_ptr, N, width, height
        );
        cudaDeviceSynchronize(); // 确保迭代顺序
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_iterations", &run_iterations, "Diffusion iterations (CUDA)");
}