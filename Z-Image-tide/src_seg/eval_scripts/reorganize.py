import argparse
import json
import os
from pathlib import Path

from PIL import Image


def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.load()
        return True
    except Exception as e:
        print(f"⚠️ 跳过损坏图片: {image_path} ({e})")
        return False


def create_empty_labelme_json(image_name, save_path, height=1024, width=1024):
    data = {
        "version": "4.5.6",
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    with open(save_path, "w") as f:
        json.dump(data, f, indent=4)


def process_image(src_path, dst_path, do_crop=False, crop_left=False):
    """
    处理单张图片：
    - do_crop=True: 裁剪 512x512
    - crop_left=True: 取最左边；False: 取最右边
    """
    if dst_path.exists() or dst_path.is_symlink():
        dst_path.unlink()

    if do_crop:
        try:
            with Image.open(src_path) as img:
                w, h = img.size

                if crop_left:
                    crop_box = (0, 0, 512, 512)
                else:
                    crop_box = (w - 512, 0, w, 512)

                cropped_img = img.crop(crop_box)
                cropped_img.save(dst_path)
                return 512, 512
        except Exception as e:
            print(f"❌ 图片裁剪失败 {src_path.name}: {e}")
            return 1024, 1024
    else:
        try:
            os.symlink(src_path, dst_path)
            return 1024, 1024
        except OSError as e:
            print(f"⚠️ 链接失败: {src_path.name} -> {e}")
            return 1024, 1024


def reorganize_dataset(src_root, dst_root, do_crop=False, crop_left=False):
    src_path = Path(src_root).resolve()
    dst_path = Path(dst_root).resolve()

    if not src_path.exists():
        print(f"❌ 源文件夹不存在: {src_path}")
        return

    scenarios = [d for d in src_path.iterdir() if d.is_dir() and not d.name.startswith(".")]

    print(f"🔍 发现 {len(scenarios)} 个场景")
    mode_str = "[全图软链接]"
    if do_crop:
        mode_str = f"[裁剪 512x512 - {'最左边' if crop_left else '最右边'}]"
    print(f"🛠️  模式: {mode_str}")

    for scenario_dir in scenarios:
        scenario_name = scenario_dir.name
        target_scenario_dir = dst_path / scenario_name

        target_bench_img = target_scenario_dir / "benchmark" / "img"
        target_bench_json = target_scenario_dir / "benchmark" / "json"
        target_label_img = target_scenario_dir / "label" / "img"
        target_label_json = target_scenario_dir / "label" / "json"

        for p in [target_bench_img, target_bench_json, target_label_img, target_label_json]:
            p.mkdir(parents=True, exist_ok=True)

        src_sub_folders = []
        for subset in ("benchmark", "label"):
            img_dir = scenario_dir / subset / "img"
            flat_dir = scenario_dir / subset
            if img_dir.exists():
                src_sub_folders.append(img_dir)
            elif flat_dir.exists():
                src_sub_folders.append(flat_dir)
        has_filled_label = False

        for src_img_dir in src_sub_folders:
            if not src_img_dir.exists():
                continue
            valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

            for img_file in src_img_dir.iterdir():
                if img_file.suffix.lower() in valid_exts and img_file.is_file():
                    if not is_valid_image(img_file):
                        continue

                    dst_img_path = target_bench_img / img_file.name
                    final_h, final_w = process_image(img_file, dst_img_path, do_crop, crop_left)

                    json_name = img_file.stem + ".json"
                    dst_json_path = target_bench_json / json_name
                    create_empty_labelme_json(
                        img_file.name, dst_json_path, height=final_h, width=final_w
                    )

                    if not has_filled_label:
                        dst_label_img_path = target_label_img / img_file.name
                        l_h, l_w = process_image(img_file, dst_label_img_path, do_crop, crop_left)

                        dst_label_json_path = target_label_json / json_name
                        create_empty_labelme_json(
                            img_file.name, dst_label_json_path, height=l_h, width=l_w
                        )
                        has_filled_label = True

        print(f"✅ 处理场景: {scenario_name}")

    print("-" * 30)
    print("🎉 全部完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重组数据集 (支持裁剪左/右)")
    parser.add_argument("--src", type=str, required=True, help="源数据集路径")
    parser.add_argument("--dst", type=str, required=True, help="目标输出路径")
    parser.add_argument("--crop", action="store_true", help="是否开启裁剪模式")
    parser.add_argument(
        "--crop_left", action="store_true", help="裁剪模式下是否取最左边 (默认取右边)"
    )

    args = parser.parse_args()
    reorganize_dataset(args.src, args.dst, do_crop=args.crop, crop_left=args.crop_left)
