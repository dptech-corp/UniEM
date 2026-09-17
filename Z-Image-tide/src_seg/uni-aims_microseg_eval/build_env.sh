# 有时候开发机连不上github，这里直接把repo下载下来本地安装
cd /instrument/micro_img/users/xiazhiyi/misc/detectron2
pip install -e . --no-build-isolation # --no-build-isolation 避免触发PEP 517 build isolation
cd - 
cd /instrument/micro_img/users/xiazhiyi/misc/Mask2Former/mask2former/modeling/pixel_decoder/ops
sh make.sh
cd -
cd /instrument/micro_img/users/xiazhiyi/misc/panopticapi
pip install -e .
cd - 
cd /instrument/micro_img/users/xiazhiyi/misc/segmentation_models.pytorch
pip install -e .
cd - 

pip install -r requirements.txt 


# 安装uniaims
cd /instrument/micro_img/users/xiazhiyi/sem/particle-recognition/
pip install -r requirement_only4benchmark.txt
pip install -e . --no-deps
cd - 

# 安装flow计算的cuda工具
cd /instrument/micro_img/users/xiazhiyi/sem/uni-aims_microseg/semantic_sam/utils/ops/m2f_cuda
pip install -e . --no-build-isolation # --no-build-isolation 避免触发PEP 517 build isolation
cd -

# huggingface模型
# rm -rf /root/.cache /root/.cellpose
# ln -s /instrument/micro_img/users/xiazhiyi/.cache /root/.cache
# ln -s /instrument/micro_img/users/xiazhiyi/.cellpose /root/.cellpose