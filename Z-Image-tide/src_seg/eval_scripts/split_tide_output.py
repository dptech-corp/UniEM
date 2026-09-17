"""Split TIDE concatenated output images (2048x512) into separate
flowmap and generated-image directories.

Input  : <input_dir>/<scenario>/{benchmark,label}/img/*.png   (2048x512 拼接图)
Output : <output_dir>/{flowmap,gen}/<scenario>/{benchmark,label}/img/*.png   (512x512)

输出结构与输入一致（保留 benchmark 与 label 的区分），方便与原图 one-to-one 对齐。
"""

import argparse
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm


SUBSETS = ("benchmark", "label")


def split_images(input_dir, output_dir):
    input_path = Path(input_dir)
    flowmap_root = Path(output_dir) / "flowmap"
    gen_root = Path(output_dir) / "gen"

    total = 0
    for scenario_dir in sorted(input_path.iterdir()):
        if not scenario_dir.is_dir():
            continue
        for subset in SUBSETS:
            img_dir = scenario_dir / subset / "img"
            if img_dir.exists():
                total += sum(1 for _ in img_dir.glob("*.png"))

    count = 0
    skipped = 0
    with tqdm(total=total, desc="Splitting TIDE outputs", unit="img") as pbar:
        for scenario_dir in sorted(input_path.iterdir()):
            if not scenario_dir.is_dir():
                continue
            scenario = scenario_dir.name

            for subset in SUBSETS:
                img_dir = scenario_dir / subset / "img"
                if not img_dir.exists():
                    continue

                flow_out = flowmap_root / scenario / subset / "img"
                gen_out = gen_root / scenario / subset / "img"
                flow_out.mkdir(parents=True, exist_ok=True)
                gen_out.mkdir(parents=True, exist_ok=True)

                for img_file in sorted(img_dir.glob("*.png")):
                    flow_file = flow_out / img_file.name
                    gen_file = gen_out / img_file.name
                    if flow_file.exists() and gen_file.exists():
                        skipped += 1
                        pbar.update(1)
                        continue

                    with Image.open(img_file) as img:
                        w, h = img.size
                        if w < 2048 or h < 512:
                            tqdm.write(f"Skipping {img_file.name}: unexpected size {w}x{h}")
                            pbar.update(1)
                            continue
                        img.crop((512, 0, 1024, 512)).save(flow_file)
                        img.crop((1536, 0, 2048, 512)).save(gen_file)
                        count += 1
                    pbar.update(1)

            pbar.set_postfix(scenario=scenario, split=count, skipped=skipped)

    print(f"\nTotal images split: {count}")
    print(f"Total images skipped: {skipped}")
    print(f"  Flowmap dir  : {flowmap_root}")
    print(f"  Generated dir: {gen_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split TIDE concatenated output images")
    parser.add_argument("--input_dir", required=True,
                        help="TIDE checkpoint results dir, e.g. results/checkpoints-200000")
    parser.add_argument("--output_dir", required=True,
                        help="Base directory for split output")
    args = parser.parse_args()
    split_images(args.input_dir, args.output_dir)
