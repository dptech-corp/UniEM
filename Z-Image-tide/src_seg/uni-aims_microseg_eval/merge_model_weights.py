#!/usr/bin/env python3
"""
模型权重合并工具

支持从多个检查点文件中按前缀规则合并权重，适用于多任务模型的权重整合。
"""

import torch
import os
import argparse
import yaml
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from copy import deepcopy
from collections import OrderedDict

def convert_to_abs_path(path:str):
    if not os.path.isabs(path):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    return path

def reorder_dict_with_name_first(d: Dict) -> Dict:
    """重新排序字典，将 NAME 字段放在最前面"""
    if not isinstance(d, dict):
        return d
    result = OrderedDict()
    # 先添加 NAME（如果存在）
    if 'NAME' in d:
        result['NAME'] = d['NAME']
    # 然后添加其他字段
    for k, v in d.items():
        if k != 'NAME':
            if isinstance(v, dict):
                result[k] = reorder_dict_with_name_first(v)
            elif isinstance(v, list):
                result[k] = [reorder_dict_with_name_first(item) if isinstance(item, dict) else item for item in v]
            else:
                result[k] = v
    return dict(result)  # 转换为普通 dict，但保持顺序（Python 3.7+）

def reorder_config_keys(config: Dict) -> Dict:
    """重新排序配置文件的键，按照指定顺序排列
    
    顺序：
    1. OUTPUT_DIR
    2. WANDB
    3. MODEL
    4. TRAIN
    5. TEST
    6. SOLVER
    7. EVALUATOR
    8. DATASETS
    9. DATALOADER
    10. LOADER
    11. 之后是所有数据集（其他键）
    """
    if not isinstance(config, dict):
        return config
    
    # 定义标准键的顺序
    standard_keys_order = [
        'OUTPUT_DIR',
        'WANDB',
        'MODEL',
        'TRAIN',
        'TEST',
        'SOLVER',
        'EVALUATOR',
        'DATASETS',
        'DATALOADER',
        'LOADER'
    ]
    
    result = OrderedDict()
    
    # 先按顺序添加标准键
    for key in standard_keys_order:
        if key in config:
            if isinstance(config[key], dict):
                result[key] = reorder_dict_with_name_first(config[key])
            else:
                result[key] = config[key]
    
    # 然后添加其他键（数据集等）
    for key, value in config.items():
        if key not in standard_keys_order:
            if isinstance(value, dict):
                result[key] = reorder_dict_with_name_first(value)
            elif isinstance(value, list):
                result[key] = [reorder_dict_with_name_first(item) if isinstance(item, dict) else item for item in value]
            else:
                result[key] = value
    
    return dict(result)  # 转换为普通 dict，但保持顺序（Python 3.7+）
        
def merge_model_config(main_config:Dict, branch_configs:List[Dict], merged_model_path:str):
    """合并模型配置：主分支 + 多个副分支
    
    Args:
        main_config: 主分支的 MODEL 配置（会被 deepcopy）
        branch_configs: 副分支的 MODEL 配置列表，每个可包含 '_pp_only' 标记表示只合并 POSTPROCESSOR
        merged_model_path: 合并后的模型路径
    """
    om_config = deepcopy(main_config)
    
    if 'BACKBONE' in om_config and 'HF_MODEL' in om_config['BACKBONE'] and 'LOCAL_PATH' in om_config['BACKBONE']['HF_MODEL']:
        om_config['BACKBONE']['HF_MODEL']['LOCAL_PATH'] = convert_to_abs_path(om_config['BACKBONE']['HF_MODEL']['LOCAL_PATH'])

    # 合并所有副分支
    for branch_config in branch_configs:
        pp_only = branch_config.get('_pp_only', False)
        
        # 如果是 pp_only 模式，只合并 POSTPROCESSOR，跳过 MULTIDECODER
        if not pp_only:
            # NAME 取并集
            if 'MULTIDECODER' in om_config and 'MULTIDECODER' in branch_config:
                if 'NAME' in om_config['MULTIDECODER'] and 'NAME' in branch_config['MULTIDECODER']:
                    om_config['MULTIDECODER']['NAME'] = list(set(om_config['MULTIDECODER']['NAME'] + branch_config['MULTIDECODER']['NAME']))
                branch_decoder_config = deepcopy(branch_config['MULTIDECODER'])
                branch_decoder_config.pop('NAME', None)
                om_config['MULTIDECODER'].update(branch_decoder_config)

        if 'POSTPROCESSOR' in om_config and 'POSTPROCESSOR' in branch_config:
            # 检查是否使用多后处理器（multi-pp）结构
            is_multi_pp = 'DEFAULT' in om_config['POSTPROCESSOR']
            
            if is_multi_pp:
                # 多后处理器模式：将副分支的 postprocessor 作为新的命名管线添加
                pp_name = branch_config.get('_pp_name')  # 从分支配置获取管线名称
                if pp_name:
                    om_config['POSTPROCESSOR'][pp_name] = deepcopy(branch_config['POSTPROCESSOR'])
                else:
                    # 如果没有指定 pp_name，尝试从 MULTIDECODER.NAME 推断
                    if 'MULTIDECODER' in branch_config and 'NAME' in branch_config['MULTIDECODER']:
                        decoder_names = branch_config['MULTIDECODER']['NAME']
                        if decoder_names:
                            # 使用第一个 decoder 名称生成 pp_name，如 pore_decoder -> PORE_PP
                            inferred_name = decoder_names[0].replace('_decoder', '').upper() + '_PP'
                            om_config['POSTPROCESSOR'][inferred_name] = deepcopy(branch_config['POSTPROCESSOR'])
            else:
                # 旧模式：合并 NAME 和 PRECURSOR（兼容性保留）
                if 'NAME' in om_config['POSTPROCESSOR'] and 'NAME' in branch_config['POSTPROCESSOR']:
                    om_config['POSTPROCESSOR']['NAME'] = list(set(om_config['POSTPROCESSOR']['NAME'] + branch_config['POSTPROCESSOR']['NAME']))
                if 'OUTPUT' in om_config['POSTPROCESSOR'] and 'OUTPUT' in branch_config['POSTPROCESSOR']:
                    if 'PRECURSOR' in om_config['POSTPROCESSOR']['OUTPUT'] and 'PRECURSOR' in branch_config['POSTPROCESSOR']['OUTPUT']:
                        om_config['POSTPROCESSOR']['OUTPUT']['PRECURSOR'] = list(set(om_config['POSTPROCESSOR']['OUTPUT']['PRECURSOR'] + branch_config['POSTPROCESSOR']['OUTPUT']['PRECURSOR']))
                branch_postprocessor_config = deepcopy(branch_config['POSTPROCESSOR'])
                branch_postprocessor_config.pop('NAME', None)
                if 'OUTPUT' in branch_postprocessor_config:
                    branch_postprocessor_config.pop('OUTPUT', None)
                om_config['POSTPROCESSOR'].update(branch_postprocessor_config)

    om_config['WEIGHTS'] = merged_model_path
    
    # 重新排序，确保 MULTIDECODER 和 POSTPROCESSOR 中的 NAME 在最前面
    if 'MULTIDECODER' in om_config:
        om_config['MULTIDECODER'] = reorder_dict_with_name_first(om_config['MULTIDECODER'])
    if 'POSTPROCESSOR' in om_config:
        om_config['POSTPROCESSOR'] = reorder_dict_with_name_first(om_config['POSTPROCESSOR'])
    
    return om_config

def merge_all_config(main_config: Dict, branch_configs: List[Dict], merged_model_path: str):
    """合并完整配置：主分支 + 多个副分支
    
    Args:
        main_config: 主分支的完整配置（会被 deepcopy）
        branch_configs: 副分支的完整配置列表
        merged_model_path: 合并后的模型路径
    """
    om_config = deepcopy(main_config)
    
    # 合并 MODEL 部分
    if 'MODEL' in om_config:
        branch_model_configs = []
        for branch_config in branch_configs:
            if 'MODEL' in branch_config:
                branch_model_configs.append(branch_config['MODEL'])
        if branch_model_configs:
            om_config['MODEL'] = merge_model_config(om_config['MODEL'], branch_model_configs, merged_model_path)
        else:
            om_config['MODEL']['WEIGHTS'] = merged_model_path
    else:
        # 如果主分支没有 MODEL，从第一个副分支获取
        for branch_config in branch_configs:
            if 'MODEL' in branch_config:
                om_config['MODEL'] = deepcopy(branch_config['MODEL'])
                om_config['MODEL']['WEIGHTS'] = merged_model_path
                break

    # 合并 DATASETS
    for branch_config in branch_configs:
        if 'DATASETS' in om_config and 'DATASETS' in branch_config:
            if 'TRAIN' in om_config['DATASETS'] and 'TRAIN' in branch_config['DATASETS']:
                om_config['DATASETS']['TRAIN'] = list(set(om_config['DATASETS']['TRAIN'] + branch_config['DATASETS']['TRAIN']))
            if 'TEST' in om_config['DATASETS'] and 'TEST' in branch_config['DATASETS']:
                om_config['DATASETS']['TEST'] = list(set(om_config['DATASETS']['TEST'] + branch_config['DATASETS']['TEST']))
    
    om_config['OUTPUT_DIR'] = os.path.dirname(merged_model_path)

    # 合并其他配置（从所有副分支）
    keys_to_pop = ['DATALOADER', 'DATASETS', 'EVALUATOR', 'LOADER', 'OUTPUT_DIR', 'MODEL', 'SOLVER', 'WANDB', 'TEST', 'TRAIN']
    for branch_config in branch_configs:
        branch_config_copy = deepcopy(branch_config)
        for key in keys_to_pop:
            branch_config_copy.pop(key, None)
        om_config.update(branch_config_copy)
    
    return om_config
    
def merge_config(main_config_path: str, branch_ckpt_configs: List[Dict], merged_model_path: str, eval:bool=False):
    """合并配置文件：主分支 + 多个副分支
    
    Args:
        main_config_path: 主分支配置文件路径
        branch_ckpt_configs: 副分支检查点配置列表，每个包含 'config_path'、可选的 'pp_name' 和 'pp_only'
        merged_model_path: 合并后的模型路径
        eval: 是否返回完整配置（True）或只返回 MODEL 部分（False）
    """
    main_config = load_config(main_config_path)
    
    # 加载分支配置并注入 _pp_name 和 _pp_only
    branch_configs = []
    for ckpt_cfg in branch_ckpt_configs:
        bc = load_config(ckpt_cfg['config_path'])
        if 'pp_name' in ckpt_cfg:
            bc['MODEL']['_pp_name'] = ckpt_cfg['pp_name']  # 注入到 MODEL 配置中
        if ckpt_cfg.get('pp_only', False):
            bc['MODEL']['_pp_only'] = True  # 标记为只合并 POSTPROCESSOR
        branch_configs.append(bc)
    
    if eval:
        output_config = merge_all_config(main_config, branch_configs, merged_model_path)
    else:
        # 只返回 MODEL 部分
        main_model = main_config.get('MODEL', {})
        branch_models = [bc.get('MODEL', {}) for bc in branch_configs if 'MODEL' in bc]
        
        if main_model:
            merged_model = merge_model_config(main_model, branch_models, merged_model_path)
        elif branch_models:
            merged_model = deepcopy(branch_models[0])
            merged_model['WEIGHTS'] = merged_model_path
        else:
            merged_model = {'WEIGHTS': merged_model_path}
        
        # 将 MODEL 配置包装在 MODEL 键下
        output_config = {'MODEL': merged_model}
    
    return output_config

def load_sd(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"检查点文件不存在: {path}")
    obj = torch.load(path, map_location="cpu")
    return obj.get("model", obj.get("state_dict", obj))


def filter_keys(keys, prefixes: Optional[List[str]] = None, 
                substr: Optional[List[str]] = None,
                exclude_prefixes: Optional[List[str]] = None,
                exclude_substr: Optional[List[str]] = None) -> List[str]:
    seen = set()
    out = []
    for k in keys:
        # 排除检查
        if exclude_prefixes and any(k.startswith(p) for p in exclude_prefixes):
            continue
        if exclude_substr and any(s in k for s in exclude_substr):
            continue
        
        # 包含检查
        hit = False
        if prefixes and any(k.startswith(p) for p in prefixes):
            hit = True
        if substr and any(s in k for s in substr):
            hit = True
        
        if hit and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def preview(name: str, keys, n: int = 15):
    keys = list(keys)
    print(f"[{name}] total keys = {len(keys)}")
    for i, k in enumerate(keys[:n]):
        print(f"  {i+1:02d}: {k}")
    if len(keys) > n:
        print(f"  ... ({len(keys) - n} more)")


def merge_weights(
    checkpoint_configs: List[Dict],
    save_model_path: str,
    verbose: bool = True,
    preview_n: int = 15
) -> Dict:
    # 加载所有检查点（跳过没有 path 的配置，这些只用于合并 POSTPROCESSOR 配置）
    state_dicts = {}
    for config in checkpoint_configs:
        name = config["name"]
        path = config.get("path")
        
        # 如果 path 为空或 None，跳过权重加载（仅用于合并 POSTPROCESSOR 配置）
        if not path:
            if verbose:
                print(f"\n跳过检查点: {name} (无 path，仅合并 POSTPROCESSOR 配置)")
            continue
            
        if verbose:
            print(f"\n加载检查点: {name}")
            print(f"  路径: {path}")
        state_dicts[name] = load_sd(path)
        if verbose:
            preview(f"{name} (all)", state_dicts[name].keys(), n=preview_n)
    
    # 合并权重
    merged = {}
    conflicts = []  # 记录冲突的 key
    
    for config in checkpoint_configs:
        name = config["name"]
        
        # 跳过没有加载权重的检查点
        if name not in state_dicts:
            continue
            
        sd = state_dicts[name]
        
        # 提取匹配的 keys
        keys = filter_keys(
            sd.keys(),
            prefixes=config.get("prefixes"),
            substr=config.get("substr"),
            exclude_prefixes=config.get("exclude_prefixes"),
            exclude_substr=config.get("exclude_substr")
        )
        
        if verbose:
            prefix_str = ", ".join(config.get("prefixes", []))
            preview(f"{name} (filtered)", keys, n=preview_n)
        
        # 合并到 merged
        for k in keys:
            if k in merged:
                conflicts.append((k, name, merged[k].shape, sd[k].shape))
            merged[k] = sd[k]
    
    # 报告冲突
    if conflicts:
        print("\n警告: 发现以下 key 冲突（后加载的覆盖先加载的）:")
        for k, source, old_shape, new_shape in conflicts:
            print(f"  {k}: {old_shape} -> {new_shape} (来自 {source})")
    
    if verbose:
        print(f"\n合并完成: 共 {len(merged)} 个 keys")
    
    return merged


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="合并多个模型检查点的权重",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用命令行参数（第一个检查点默认为主分支）
  python merge_model_weights.py \\
    --checkpoint joint /path/to/joint.pth --prefixes model.backbone. model.flow_prob_decoder. \\
    --checkpoint pore /path/to/pore.pth --prefixes model.pore_decoder. \\
    --checkpoint another /path/to/another.pth --prefixes model.another_decoder. \\
    --save /path/to/output_folder

  # 使用配置文件（推荐，支持多个模型合并）
  python merge_model_weights.py --config config.yaml

配置文件格式 (YAML):
  checkpoints:
    - name: joint
      main: true  # 指定为主分支（可选，默认第一个为主分支）
      config: /path/to/joint.yaml  # 可选，不设定默认在模型路径对应目录下面找config.yaml
      path: /path/to/joint.pth  # 模型路径
      prefixes:
        - model.backbone.
        - model.flow_prob_decoder.
      substr:  # 可选
        - decoder
    - name: pore
      config: /path/to/pore.yaml  # 可选
      path: /path/to/pore.pth
      prefixes:
        - model.pore_decoder.
    - name: another
      # config 字段可选，如果不设定会在 path 所在目录查找 config.yaml
      path: /path/to/another.pth
      prefixes:
        - model.another_decoder.
    - name: pp_only_example
      # 如果 path 为空，则只合并 POSTPROCESSOR 配置，不合并模型权重
      config: /path/to/pp_only.yaml  # 此时必须指定 config
      path:  # 空路径表示不读取 pth 文件
      pp_name: EXAMPLE_PP
  save_folder: /path/to/output_folder
        """
    )
    
    # 配置文件方式
    parser.add_argument("--config", "-c", type=str, help="YAML 配置文件路径（如果提供，将忽略其他命令行参数）")
    
    # 命令行方式
    parser.add_argument("--checkpoint", "-ckpt", action="append", nargs="+", metavar=("NAME", "PATH"), help="检查点配置，格式: --checkpoint NAME PATH [--prefixes PREFIX ...] [--substr SUBSTR ...]。可多次使用")
    parser.add_argument("--prefixes", action="append", nargs="+", help="当前检查点的 key 前缀列表（需与 --checkpoint 配对使用）")
    parser.add_argument("--substr", action="append", nargs="+", help="当前检查点的 key 子串列表（可选，需与 --checkpoint 配对使用）")
    parser.add_argument("--exclude-prefixes", action="append", nargs="+", help="当前检查点要排除的前缀列表（可选）")
    parser.add_argument("--exclude-substr", action="append", nargs="+", help="当前检查点要排除的子串列表（可选）")
    parser.add_argument("--save", "-s", type=str, help="权重以及config输出目录")
    parser.add_argument("--quiet", "-q", action="store_true", help="静默模式，不显示详细信息")
    parser.add_argument("--preview-n", type=int, default=15, help="预览时显示的 key 数量（默认: 15）")
    parser.add_argument("--eval", action="store_true", help="返回完整配置（默认: False，只返回 MODEL 部分）")
    
    args = parser.parse_args()
    
    # 从配置文件加载
    if args.config:
        config = load_config(args.config)
        checkpoint_configs = config["checkpoints"]
        save_folder = config.get("save_folder", args.save)
        if not save_folder:
            raise ValueError("必须指定 save_folder（在配置文件中或通过 --save 参数）")
        
        # 从配置文件读取 eval 参数，如果没有则使用命令行参数
        eval_mode = config.get("eval", args.eval)
        
        save_model_path = os.path.join(save_folder, "model_final_merged.pth")
        save_config_path = os.path.join(save_folder, "config.yaml")
    else:
        # 从命令行参数构建配置
        if not args.checkpoint:
            parser.error("必须提供 --checkpoint 参数或 --config 配置文件")
        if not args.save:
            parser.error("必须提供 --save 参数指定保存路径")
        
        checkpoint_configs = []
        prefixes_list = args.prefixes or []
        substr_list = args.substr or []
        exclude_prefixes_list = args.exclude_prefixes or []
        exclude_substr_list = args.exclude_substr or []
        
        for i, ckpt_args in enumerate(args.checkpoint):
            if len(ckpt_args) < 2:
                parser.error(f"检查点配置格式错误: {ckpt_args}，应为 NAME PATH")
            name, path = ckpt_args[0], ckpt_args[1]
            
            config = {
                "name": name,
                "path": path,
                "prefixes": prefixes_list[i] if i < len(prefixes_list) else [],
            }
            
            if i < len(substr_list):
                config["substr"] = substr_list[i]
            if i < len(exclude_prefixes_list):
                config["exclude_prefixes"] = exclude_prefixes_list[i]
            if i < len(exclude_substr_list):
                config["exclude_substr"] = exclude_substr_list[i]
            
            checkpoint_configs.append(config)
        
        save_folder = args.save
        save_model_path = os.path.join(save_folder, "model_final_merged.pth")
        save_config_path = os.path.join(save_folder, "config.yaml")
        eval_mode = args.eval
    
    # 确保保存目录存在
    os.makedirs(save_folder, exist_ok=True)
    
    # 执行合并
    merged = merge_weights(
        checkpoint_configs,
        save_model_path,
        verbose=not args.quiet,
        preview_n=args.preview_n
    )
    
    # 检查是否有 config 路径并确定主分支
    if len(checkpoint_configs) < 2:
        raise ValueError("至少需要2个检查点配置才能合并")
    
    # 确定主分支：查找 main=True 的配置，如果没有则使用第一个
    main_index = None
    for i, ckpt_config in enumerate(checkpoint_configs):
        if ckpt_config.get('main', False):
            main_index = i
            break
    
    if main_index is None:
        main_index = 0  # 默认第一个为主分支
    
    # 获取配置路径，如果未指定则在模型路径所在目录查找 config.yaml
    def get_config_path(ckpt_config, index):
        config_path = ckpt_config.get('config')
        if config_path:
            return config_path
        # 如果未指定 config，在模型路径所在目录查找 config.yaml
        model_path = ckpt_config.get('path')
        if model_path:
            config_path = os.path.join(os.path.dirname(model_path), 'config.yaml')
            if os.path.exists(config_path):
                return config_path
            else:
                raise ValueError(f"检查点配置（索引 {index}）中未指定 'config' 字段，且模型路径所在目录不存在 config.yaml: {config_path}")
        else:
            # 如果没有 path，必须有 config 字段
            raise ValueError(f"检查点配置（索引 {index}）中 'path' 为空时必须指定 'config' 字段")
    
    # 判断是否为 pp_only 模式（path 为空则只合并 POSTPROCESSOR）
    def is_pp_only(ckpt_config):
        return not ckpt_config.get('path')
    
    main_config_path = get_config_path(checkpoint_configs[main_index], main_index)
    branch_ckpt_configs = []
    for i, ckpt_config in enumerate(checkpoint_configs):
        if i != main_index:
            branch_ckpt_configs.append({
                'config_path': get_config_path(ckpt_config, i),
                'pp_name': ckpt_config.get('pp_name'),  # 传递 pp_name
                'pp_only': is_pp_only(ckpt_config)  # 传递 pp_only 标记
            })
    
    output_config = merge_config(main_config_path, branch_ckpt_configs, save_model_path, eval=eval_mode)
    
    # 重新排序配置文件的键
    output_config = reorder_config_keys(output_config)

    with open(save_config_path, 'w', encoding='utf-8') as f:
        # 使用 None 让 PyYAML 智能选择格式：短列表用流式 [ ]，长列表用块式 -
        yaml.dump(output_config, f, default_flow_style=None, allow_unicode=True, sort_keys=False)
    
    # 保存
    torch.save({"model": merged}, save_model_path)
    print(f"\n合并后的权重已保存到: {save_model_path}")
    print(f"\n合并后的config已保存到: {save_config_path}")

if __name__ == "__main__":
    main()