# cli

### 训练方法

1. **配置修改**  
   在 `config` 中调整以下字段，注释见config中：
   - `ROOT`
   - `LMDB_PATH`
   - `TAG`
   - `BACKBONE`
   - `weight`

2. **默认配置说明**  
   默认使用 `samcp_scenario_prompt_4x90_vitb.yaml`，用于真实数据且不加载预训练模型。

3. **启动训练命令**  
   ```bash
   python train_net.py --num-gpus 2 --config-file configs/dp_project/uni-aims_microseg/configs/samcp_scenario_prompt_4x90_vitb.yaml OUTPUT_DIR=./experiments/xxx
   ```

4. **查看训练过程**  
   使用 TensorBoard：
   ```bash
   tensorboard --logdir=OUTPUT_DIR
   ```

---

### 推理

```bash
python inference_on_folder.py
```

- 在代码中设置推理所需的路径和文件夹。
- 一般不使用本脚本推理，评估中有可视化结果。

---

### 评估

1. **评估命令**  
   ```bash
   python train_net.py --eval_only --resume --num-gpus 1 --config-file configs/samcp_scenario_prompt_4x90_vitb2.yaml OUTPUT_DIR=./experiments/xxx
   ```

2. **输出内容**
   - log, 权重，结果csv文件
   - 可视化结果保存在对应子目录中


## 本地
```bash
# train
python train_net.py --num-gpus 1  --config-file configs/samcp_scenario_prompt_4x90_vitb.yaml OUTPUT_DIR=./experiments/xxx
# test on weights
python train_net.py --num-gpus 1  --config-file configs/samcp_scenario_prompt_4x90_vitb.yaml --eval_only MODEL.WEIGHTS=./experiments/xxx/model_final.pth WANDB.ENABLED=False
# test on latest checkpoint
python train_net.py --num-gpus 1  --config-file experiments/xxx/config.yaml --eval_only --resume WANDB.ENABLED=False
```

## 火山开发机worker
```bash
volc ml_devinstance launch \
    --resource_queue_id q-20241216221209-gnjnz \
    --flavor_id ml.xni3c.22xlarge \
    python train_net.py \
        --num-gpus 4  \
        --config-file configs/samcp_scenario_prompt_4x90_vitb.yaml \
        OUTPUT_DIR=./experiments/vitb_fromsct_remove_copypaste
```

```
volc ml_devinstance launch \
    --resource_queue_id q-20250923160855-fx6gz \
    --flavor_id ml.xni3c.22xlarge \
    python train_net.py \
        --num-gpus 4  \
        --config-file configs/samcp_scenario_prompt_4x90_vitb.yaml \
        OUTPUT_DIR=./experiments/vitb_fromsct_remove_copypaste
```

### 其他参数
```txt
# config 参数，参照configs/SEM_scenario_lmdb.yaml
OUTPUT_DIR=./experiments/xxx  #实验相关权重，log，vis，tensorboard等保存路径
SOLVER.BASE_LR=0.01  #学习率
SOLVER.OPTIMIZER="ADAMW"  #优化器
SOLVER.MAX_ITER=60000  #迭代次数
WANDB.ENABLED=False  #是否使用wandb记录实验结果
BACKBONE: 
 NAME: vit_b 
 PRETRAINED: "./weights/sam_vit_b_01ec64.pth" #预训练模型路径，不使用则为空串
STEPS: #更新学习率批次，需小于MAX_ITER
WEIGHTS: # 权重路径


# queue_id
# 4090-public
q-20241226174015-qfbw5
# 4090-lab
q-20241226173913-6x8qs

# flavor_id
# 单卡
ml.xni3c.5xlarge
# 双卡
ml.xni3c.11xlarge
# 四卡
ml.xni3c.22xlarge
# 八卡
ml.xni3c.45xlarge
```

## 火山自定义任务
```bash
# 修改 volc_run_train.sh 中的运行命令
# 修改 volc_A100preemptible.yaml 中的配置
volc ml_task submit -c volc_A100preemptible.yaml --links --set TaskName="cp_sam_0313"
```

python train_net.py \
    --num-gpus 1  \
    --config-file configs/samcp_scenario.yaml \
    TRAIN.BATCH_SIZE_TOTAL = 1