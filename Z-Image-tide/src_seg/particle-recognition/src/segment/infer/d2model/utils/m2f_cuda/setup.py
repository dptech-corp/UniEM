from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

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
                    '-gencode=arch=compute_86,code=sm_86', # 根据GPU架构修改
                    '--use_fast_math'
                ]
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)