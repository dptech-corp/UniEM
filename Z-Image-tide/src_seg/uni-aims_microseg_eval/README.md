# uni-aims_microseg


## 安装

推荐pytorch2.2

```bash
pip install python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install -r requirements.txt

# 安装MSDA 
git clone https://github.com/facebookresearch/Mask2Former.git
cd Mask2Former/mask2former/modeling/pixel_decoder/ops
sh make.sh
cd - 

# 安装flow计算的cuda工具
cd models/utils/ops/m2f_cuda
python setup.py develop
cd -

# 安装uniaims
cd path/to/particle_recognition
pip install -e .
```

## 常用命令

[cheetsheet](./cheatsheet.md)


## 可能遇到的问题

[Q&A](./Q%26A.md)


