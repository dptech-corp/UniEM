# Q&A

### 1. 安装依赖的时候出现bug
部分依赖需先安装torch，推荐版本torch2.2

### 2. 直接从远程安装detection2失败
参考[volc_build_env.sh](./volc_build_env.sh)，先git到本地再install

### 3. train的时候configs中的FPN文件有bug
可以选择最新配置文件`samcp_scenario_prompt_4x90_vitb.yaml`运行

### 4. 创建lmdb卡住
多卡创建lmdb时可能会出现，用单卡先创建lmdb，再换多卡训练

### 5. `inference_on_folder.py`中`_extractor.py`模块缺失
暂时忽略

### 6. 训练时OOM
选择多卡机训练

### 7. 评测时卡住
尝试使用单卡机评测

### 8. 训练卡在iter0
开发机提交任务可能需要等待5-7分钟拷数据

