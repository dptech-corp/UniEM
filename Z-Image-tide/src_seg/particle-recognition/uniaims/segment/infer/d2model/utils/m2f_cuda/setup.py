from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch

device_capability = torch.cuda.get_device_capability()
compute_capability = f"{device_capability[0]}{device_capability[1]}"

# 根据计算能力设置编译选项
gencode = f'-gencode=arch=compute_{compute_capability},code=sm_{compute_capability}'


setup(
    name='m2f_cuda',
    ext_modules=[
        CUDAExtension(
            name='m2f_cuda',
            sources=[
                'extend.cu',
                'cuda/kernel.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3',
                    gencode,
                    '--use_fast_math'
                ]
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)