import os
import torch
import detectron2.utils.comm as comm
from detectron2.data import MetadataCatalog
from detectron2.evaluation import (
    DatasetEvaluators
)
from .scenario_evaluation import ScenarioSegEvaluator
from .semantic_evaluation import SemanticSegEvaluator
from .poreseg_evaluation import PoreSegEvaluator
from .particleseg_evaluation import ParticleSegEvaluator

def build_evaluator(cfg, dataset_name, output_folder=None):
    if output_folder is None:
        output_folder = os.path.join(cfg["OUTPUT_DIR"], "inference")
    evaluator_list = []
    evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type

    if evaluator_type == "scenario_sem_seg":
        return ScenarioSegEvaluator(dataset_name, cfg=cfg, output_dir=output_folder)
    elif evaluator_type =="semantic_sem_seg":
        return SemanticSegEvaluator(dataset_name, cfg=cfg, output_dir=output_folder)
    elif evaluator_type == "pore_seg":
        return PoreSegEvaluator(dataset_name, cfg=cfg, output_dir=output_folder)
    elif evaluator_type == "particle_seg":
        return ParticleSegEvaluator(dataset_name, cfg=cfg, output_dir=output_folder)
    # cfg_model_decoder_test = cfg["MODEL"]["DECODER"]["TEST"]

    if len(evaluator_list) == 0:
        raise NotImplementedError(
            "no Evaluator for the dataset {} with the type {}".format(
                dataset_name, evaluator_type
            )
        )
    elif len(evaluator_list) == 1:
        return evaluator_list[0]
    
    return DatasetEvaluators(evaluator_list)