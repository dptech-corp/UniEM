from inference import *
import shutil
import argparse
from pathlib import Path
import os
import shutil
from pathlib import Path
import hashlib

def load_and_split_dirs(root_dir, extensions=('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'), n_splits=4):
    """
    递归获取目录并拆分为稳定的n份
    
    参数:
        root_dir: 根目录路径
        extensions: 图像扩展名元组
        n_splits: 要拆分的份数
        
    返回:
        list: 包含n个子列表的列表，每个子列表是均分的目录路径
    """
    # 1. 获取所有包含图片的目录（去重）
    dirs = set()
    for dirpath, _, filenames in os.walk(root_dir):
        if any(f.lower().endswith(extensions) for f in filenames):
            dirs.add(os.path.normpath(dirpath))  # 规范化路径格式
    
    # 2. 转换为有序列表并排序以保证确定性
    sorted_dirs = sorted(dirs)
    
    # 3. 使用哈希值进行稳定分组
    split_groups = [[] for _ in range(n_splits)]
    flag_app = False
    dirs_app = []
    for dir_path in sorted_dirs:
        if 'app_颗粒' in dir_path:
            flag_app = True
            dirs_app.append(dir_path)

    if not flag_app:
        for dir_path in sorted_dirs:
            # 使用SHA256哈希确保跨运行一致性
            hash_int = int(hashlib.sha256(dir_path.encode('utf-8')).hexdigest(), 16)
            group_idx = hash_int % n_splits
            split_groups[group_idx].append(dir_path)
    else:
        n_splits = n_splits - 1
        for dir_app in dirs_app:
            sorted_dirs.remove(dir_app)
            split_groups[-1].append(dir_app)
        for dir_path in sorted_dirs:
            # 使用SHA256哈希确保跨运行一致性
            hash_int = int(hashlib.sha256(dir_path.encode('utf-8')).hexdigest(), 16)
            group_idx = hash_int % n_splits
            split_groups[group_idx].append(dir_path)
        

    
    return split_groups

def load_images_dirname_from_directory(root_dir, extensions=('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
    """
    递归获取根目录下所有子目录中的图像文件路径
    
    参数:
        root_dir: 根目录路径
        extensions: 包含的图像文件扩展名元组
        
    返回:
        list: 包含所有图像文件完整路径的列表
    """
    image_paths = []
    
    # 使用os.walk递归遍历目录
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(extensions):
                # 获取完整路径并添加到列表
                full_path = os.path.join(dirpath)
                image_paths.append(full_path)
    
    return set(image_paths)

def match_and_pass_jsons(json_source_dir, image_target_root):
    """
    遍历图片文件夹，找到同名 PNG 后，从源文件夹复制 JSON 过去。
    """
    # 1. 设置路径对象
    src_path = Path(json_source_dir)
    dst_root = Path(image_target_root)

    # 检查源文件夹是否存在
    if not src_path.exists():
        print(f"❌ 错误：找不到源文件夹: {src_path}")
        return

    print(f"📂 正在扫描图片文件夹: {dst_root}")
    print(f"📂 JSON 源文件夹: {src_path}")
    print("-" * 30)

    passed_dirs = set()

    # 2. 递归遍历目标文件夹中的所有文件 (rglob 包含子目录)
    for image_file in dst_root.rglob('*.png'):
        # 获取文件名（不带后缀），例如 "cat.png" -> "cat"
        file_stem = image_file.stem
        
        # 构建对应的 json 文件名
        json_filename = f"{file_stem}.json"
        
        # 构建该 JSON 在源文件夹中的完整路径
        source_json_file = src_path / json_filename

        # 3. 检查源文件夹里是否有这个 JSON
        if source_json_file.exists():
            # 目标位置：就是当前找到的 png 图片所在的文件夹
            dirname = os.path.dirname(str(image_file))
            passed_dirs.add(dirname)



    print("-" * 30)
    print(f"🎉 匹配完成！共存在 {len(passed_dirs)} 个 已处理路径。")

    return passed_dirs

def match_and_copy_jsons(json_source_dir, image_target_root):
    """
    遍历图片文件夹，找到同名 PNG 后，从源文件夹复制 JSON 过去。
    """
    # 1. 设置路径对象
    src_path = Path(json_source_dir)
    dst_root = Path(image_target_root)

    # 检查源文件夹是否存在
    if not src_path.exists():
        print(f"❌ 错误：找不到源文件夹: {src_path}")
        return

    print(f"📂 正在扫描图片文件夹: {dst_root}")
    print(f"📂 JSON 源文件夹: {src_path}")
    print("-" * 30)

    count = 0
    
    # 2. 递归遍历目标文件夹中的所有文件 (rglob 包含子目录)
    for image_file in dst_root.rglob('*.png'):
        # 获取文件名（不带后缀），例如 "cat.png" -> "cat"
        file_stem = image_file.stem
        
        # 构建对应的 json 文件名
        json_filename = f"{file_stem}.json"
        
        # 构建该 JSON 在源文件夹中的完整路径
        source_json_file = src_path / json_filename

        # 3. 检查源文件夹里是否有这个 JSON
        if source_json_file.exists():
            # 目标位置：就是当前找到的 png 图片所在的文件夹
            destination_dir = image_file.parent
            destination_file = destination_dir / json_filename

            try:
                # 执行复制操作
                shutil.copy2(source_json_file, destination_file)
                print(f"✅ 已复制: {json_filename} -> {destination_dir}")
                count += 1
            except Exception as e:
                print(f"❌ 复制失败 {json_filename}: {e}")
        else:
            # 如果你希望看到哪些图片没有对应的 JSON，可以取消下面这行的注释
            # print(f"⚠️ 未找到对应 JSON: {file_stem}")
            pass

    print("-" * 30)
    print(f"🎉 处理完成！共复制了 {count} 个 JSON 文件。")

def parse_args():
    parser = argparse.ArgumentParser(description="Inference script to convert images to LabelMe format.")

    # 1. datadir (通常作为字符串传入，但也可以是 Path，这里按你原代码保持灵活性)
    parser.add_argument(
        '--datadir', 
        type=str, 
        required=True, 
        help='Input directory containing images (e.g., /path/to/png_all)'
    )

    # 2. output_json_dir (必须是 Path 类型)
    parser.add_argument(
        '--output_json_dir', 
        type=Path,  # 关键点：这里会自动把输入的字符串转为 Path 对象
        required=True, 
        help='Output directory for JSON files'
    )

    # 3. output_vis_dir (必须是 Path 类型)
    parser.add_argument(
        '--output_vis_dir', 
        type=Path,  # 关键点：自动转为 Path 对象
        required=True, 
        help='Output directory for visualization'
    )

    
    parser.add_argument(
        '--target_folder', 
        type=str, 
        required=True,
        help='folder of png and json'
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=4,
        help=("The nums of K folds in dataset."),
    )
    parser.add_argument(
        "--cur_fold",
        type=int,
        default=0,
        help=("The nums of K folds in dataset."),
    )

    return parser.parse_args()

def main():
    args = parse_args()
    model_name = "sam_vitb_maskonflow"

    scenario_name = "test"
    time_tag = "1219"


    # 参数获取
    
    datadir = args.datadir
    output_json_dir = args.output_json_dir
    output_vis_dir = args.output_vis_dir
    target = args.target_folder
    print(f"--> Model: {model_name}")
    print(f"--> Data Dir: {datadir}")
    print(f"--> JSON Output: {output_json_dir} (Type: {type(output_json_dir)})")
    print(f"--> Vis Output: {output_vis_dir} (Type: {type(output_vis_dir)})")

    # 自动创建输出目录 (是个好习惯，防止报错)
    if not output_json_dir.exists():
        output_json_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {output_json_dir}")
        
    if not output_vis_dir.exists():
        output_vis_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {output_vis_dir}")
    
    # 执行核心函数
    # args.output_json_dir 和 args.output_vis_dir 已经是 Path 类型了，直接传进去

    #划分总数据集到4个子集中
    whole_true_dirs = load_and_split_dirs(datadir)
    # for item in whole_true_dirs:
    #     print(item)
    true_dirs = whole_true_dirs[args.cur_fold]

    #跳过已保存在json_all中的
    passed_dirs = match_and_pass_jsons(output_json_dir, target)
    for truedatadir in true_dirs:
        print(f"正在运行: {truedatadir} ...")
        
        # 4. 调用你的函数
        if truedatadir in passed_dirs:
            print(truedatadir + 'has been segmented!!!')
        else:
            extract_2_labelme(model_name, truedatadir, output_json_dir, output_vis_dir)

        
    # match_and_copy_jsons(output_json_dir, target)
if __name__ == "__main__":
    main()



