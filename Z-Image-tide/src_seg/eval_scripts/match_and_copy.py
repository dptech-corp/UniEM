import argparse
import shutil
from pathlib import Path


def match_and_copy_jsons(json_source_dir, image_target_root):
    """
    遍历图片文件夹，找到同名 PNG 后，从源文件夹复制 JSON 过去。
    """
    src_path = Path(json_source_dir)
    dst_root = Path(image_target_root)

    if not src_path.exists():
        print(f"❌ 错误：找不到源文件夹: {src_path}")
        return

    print(f"📂 正在扫描图片文件夹: {dst_root}")
    print(f"📂 JSON 源文件夹: {src_path}")
    print("-" * 30)

    count = 0

    for image_file in dst_root.rglob("*.png"):
        file_stem = image_file.stem
        json_filename = f"{file_stem}.json"
        source_json_file = src_path / json_filename

        if source_json_file.exists():
            destination_dir = image_file.parent
            destination_file = destination_dir / json_filename

            try:
                shutil.copy2(source_json_file, destination_file)
                print(f"✅ 已复制: {json_filename} -> {destination_dir}")
                count += 1
            except Exception as e:
                print(f"❌ 复制失败 {json_filename}: {e}")

    print("-" * 30)
    print(f"🎉 处理完成！共复制了 {count} 个 JSON 文件。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script to copy and match json")
    parser.add_argument("--src", type=str, required=True, help="源json")
    parser.add_argument("--dst", type=str, required=True, help="目标输出文件夹路径")
    args = parser.parse_args()
    match_and_copy_jsons(args.src, args.dst)
