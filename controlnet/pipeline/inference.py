import json
import os
from pathlib import Path
import time

from uniaims.analysis.plotlyvis import ParticleDrawer
from uniaims.engine.extractor import Extractor
from uniaims.engine.results import Result
from uniaims.utils import datautils, fileutils

import logging
logging.basicConfig(level=logging.INFO)  # INFO to output result


def vis(result, vis_out, vis_configs, vis_field='diameter', metrics_type="particle", draw_metrics=True):
    for vis_config in vis_configs:
        drawer = ParticleDrawer(cmap='plasma')
        for emdata in result.emdatas:
            img_fig = drawer.draw_particles(
                emdata, metrics_type=metrics_type, ignore_edge=vis_config["ignore_edge"], ignore_invalid=vis_config["ignore_invalid"], color=vis_field)
            h, w = emdata.height, emdata.width
            # if h > 1024 or w > 1024:
            #     h = h // 2
            #     w = w // 2
            img_fig.write_image(
                vis_out / ('vis_' + Path(emdata.file_name).stem + f'_{vis_field}_{vis_config["name"]}.png'), width=w, height=h)
            if draw_metrics:
                fig = drawer.draw_metrics(
                    emdata, ignore_edge=vis_config["ignore_edge"], ignore_invalid=vis_config["ignore_invalid"], field=vis_field, metrics_type=metrics_type, image_fig=img_fig)
                fig.write_image(vis_out / (Path(emdata.file_name).stem + f'_{vis_field}_{vis_config["name"]}.png'))


# def extract_2_labelme(model_name, datadir, output_json_dir, output_vis_dir):
#     output_json_dir.mkdir(parents=True, exist_ok=True)
#     output_vis_dir.mkdir(parents=True, exist_ok=True)


#     # config = datautils.get_config("../test/functest/seg_config.json", model_name)
#     config = datautils.get_config("/instrument/micro_img/users/siyuan/uni-aims/particle-recognition/test/functest/seg_config.json", model_name)
#     model_config = config["config"]

#     extractor = Extractor(
#         model_source=config["model_source"],
#         model_name=config["model_name"],
#         model_config=model_config,
#     )

#     result = None

#     # option 1: run segmentation
#     print("run segmentation")
#     seg_time_start = time.time()
#     result = extractor.extract(datadir)
#     if result is None:
#         print("Fail to run segmentation!!!!")
#         return
#     seg_time_end = time.time()
#     print(f'seg time {seg_time_end-seg_time_start:0.2f} s')

#     # >>>>>>>>>>>>>>>>>> output labelme <<<<<<<<<<<<<<<<<<<<<
#     result.save2labelme(output_json_dir, ignore_edge=False, ignore_invalid=False, save_edge_tag=False)

#     # >>>>>>>>>>>>>>>>>> visualize <<<<<<<<<<<<<<<<<<<<<
#     vis_config = [
#         {
#             "name": "all",
#             "ignore_edge": False,
#             "ignore_invalid": True}  # ,
#         # {
#         #     "name": "ig_edge",
#         #     "ignore_edge": True,
#         #     "ignore_invalid": False
#         # }
#     ]
#     vis_time_start = time.time()
#     vis(result, output_vis_dir, vis_config, vis_field='diameter', metrics_type='particle', draw_metrics=False)
#     vis_time_end = time.time()
#     print(f'vis time {vis_time_end - vis_time_start:0.2f} s')




def extract_2_labelme(model_name, datadir, output_json_dir, output_vis_dir, invert_prob=False):
    """
    Args:
        model_name: 在 seg_config.json 里注册的模型名
        datadir: 输入图片所在目录
        output_json_dir: labelme json 输出目录
        output_vis_dir: 可视化输出目录
        invert_prob (bool): 默认 False，正常推理；设为 True 时，后处理阶段
            会把 cellprob 的 logit 取负（等价于 1-sigmoid(prob)），flow 不变。
            仅对 model_source=="d2" 的 cellpose 风格模型生效。
    """
    # 保持原样：创建目录
    output_json_dir.mkdir(parents=True, exist_ok=True)
    output_vis_dir.mkdir(parents=True, exist_ok=True)

    # 保持原样：获取配置
    # config = datautils.get_config("../test/functest/seg_config.json", model_name)
    config = datautils.get_config("/instrument/micro_img/users/siyuan/uni-aims/particle-recognition/test/functest/seg_config.json", model_name)
    model_config = config["config"]

    if invert_prob:
        model_config = {**model_config, "invert_prob": True}
        print("[extract_2_labelme] invert_prob=True, prob will be inverted in post-processing.")

    # 保持原样：初始化模型
    extractor = Extractor(
        model_source=config["model_source"],
        model_name=config["model_name"],
        model_config=model_config,
    )

    # 保持原样：可视化配置
    vis_config = [
        {
            "name": "all",
            "ignore_edge": False,
            "ignore_invalid": True}  # ,
       
    ]

    # ============== 修改开始：循环处理文件，跳过非图片 ==============
    
    # 1. 获取文件夹下所有文件
    all_files = os.listdir(datadir)
    
    # 2. 定义图片后缀 (根据需要添加)
    valid_suffix = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    for file_name in all_files:
        file_path = os.path.join(datadir, file_name)

        # 3. 保护逻辑：如果不是文件 或 后缀不对，直接 continue 跳过
        if not os.path.isfile(file_path):
            continue
        if not file_name.lower().endswith(valid_suffix):
            # print(f"跳过非图片文件: {file_name}") # 如果需要看跳过了啥把这行取消注释
            continue

        # --- 以下是你原来的逻辑，改为针对单张图片 file_path 运行 ---
        
        result = None

        # option 1: run segmentation
        print(f"run segmentation: {file_name}")
        seg_time_start = time.time()
        
        # 【关键】这里传具体的 file_path 而不是整个 datadir
        try:
            result = extractor.extract(file_path)
        except Exception as e:
            print(f"Error processing {file_name}: {e}")
            continue

        if result is None:
            print("Fail to run segmentation!!!!")
            continue # 改为 continue，不中断后续图片
            
        seg_time_end = time.time()
        print(f'seg time {seg_time_end-seg_time_start:0.2f} s')

        # >>>>>>>>>>>>>>>>>> output labelme <<<<<<<<<<<<<<<<<<<<<
        result.save2labelme(output_json_dir, ignore_edge=False, ignore_invalid=False, save_edge_tag=False)

        # >>>>>>>>>>>>>>>>>> visualize <<<<<<<<<<<<<<<<<<<<<
        # vis_time_start = time.time()
        # vis(result, output_vis_dir, vis_config, vis_field='diameter', metrics_type='particle', draw_metrics=False)
        # vis_time_end = time.time()
        # print(f'vis time {vis_time_end - vis_time_start:0.2f} s')