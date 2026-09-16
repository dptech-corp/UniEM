from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import torch
import yaml

from .dataset.lmdb_dataset import build_train_dataset
from .loss.flow_prob_loss import FlowProbLoss, FlowProbLossConfig
from .model import CellposeDINO, build_model
from .inference.predictor import CellposeDINOPredictor, InferenceConfig
from .postprocess.flow2mask import Flow2MaskPostprocessor, PostprocessConfig
from .preprocess.image_preprocess import ImagePreprocessor, PreprocessConfig
from .train.checkpoint import load_model_state_dict


def load_yaml_config(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config_snapshot(
    config: Dict[str, Any],
    output_dir: Union[str, Path],
    filename: str = "config.yaml",
) -> Path:
    """Write the effective training config into the experiment output directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return path

def build_preprocessor_from_config(config: Dict[str, Any]) -> ImagePreprocessor:
    preprocess_cfg = config.get("preprocess", config)
    return ImagePreprocessor(
        PreprocessConfig(
            image_size=int(preprocess_cfg["image_size"]),
            mode=preprocess_cfg.get("mode", "train"),
            normalize=bool(preprocess_cfg.get("normalize", True)),
            rgb_to_gray=bool(preprocess_cfg.get("rgb_to_gray", False)),
            pad_value=float(preprocess_cfg.get("pad_value", 0.0)),
        )
    )


def build_model_from_config(config: Dict[str, Any]) -> CellposeDINO:
    model_cfg = config.get("model", config)
    return build_model(
        variant=model_cfg.get("variant", "vitb"),
        pretrained_path=model_cfg.get("pretrained_path"),
        image_size=int(model_cfg.get("image_size", 1024)),
        patch_size=int(model_cfg.get("patch_size", 16)),
        rdrop=float(model_cfg.get("rdrop", 0.4)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
        backbone_kwargs=model_cfg.get("backbone_kwargs", {}),
    )


def build_loss_from_config(config: Dict[str, Any]) -> FlowProbLoss:
    loss_cfg = config.get("loss", {})
    return FlowProbLoss(
        FlowProbLossConfig(
            flow_loss_type=loss_cfg.get("flow_loss_type", "MSELoss"),
            flow_loss_weight=float(loss_cfg.get("flow_loss_weight", 0.5)),
            flow_mask_on_empty=bool(loss_cfg.get("flow_mask_on_empty", True)),
            prob_loss_type=loss_cfg.get("prob_loss_type", "BCEWithLogitsLoss"),
            prob_loss_weight=float(loss_cfg.get("prob_loss_weight", 1.0)),
        )
    )


def build_optimizer_from_config(config: Dict[str, Any], model: CellposeDINO) -> torch.optim.Optimizer:
    solver_cfg = config.get("solver", {})
    optimizer_name = solver_cfg.get("optimizer", "adamw").lower()
    lr = float(solver_cfg["base_lr"])
    weight_decay = float(solver_cfg.get("weight_decay", 1e-4))

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            eps=float(solver_cfg.get("adam_eps", 1e-7)),
        )
    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            eps=float(solver_cfg.get("adam_eps", 1e-7)),
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def build_train_dataset_from_config(config: Dict[str, Any]):
    dataset_cfg = config.get("dataset", {})
    preprocess_cfg = config.get("preprocess", {})
    lmdb_paths = dataset_cfg.get("train_lmdb_paths") or dataset_cfg.get("train_lmdb_path")
    if lmdb_paths is None:
        raise KeyError("dataset.train_lmdb_paths is required for training dataset")
    if isinstance(lmdb_paths, (str, Path)):
        lmdb_paths = [lmdb_paths]
    return build_train_dataset(
        lmdb_paths=lmdb_paths,
        image_size=int(preprocess_cfg.get("image_size", 1024)),
        pad_value=float(preprocess_cfg.get("pad_value", 0.0)),
        renormalize=bool(dataset_cfg.get("renormalize", True)),
        recompute_flow_after_crop=bool(dataset_cfg.get("recompute_flow_after_crop", True)),
        seed=dataset_cfg.get("seed"),
    )


def build_eval_dataset_from_config(config: Dict[str, Any]):
    dataset_cfg = config.get("dataset", {})
    lmdb_path = dataset_cfg.get("eval_lmdb_path")
    if lmdb_path is None:
        raise KeyError("dataset.eval_lmdb_path is required for eval dataset")
    from .evaluation.lmdb_eval import LMDBRawEvalDataset

    return LMDBRawEvalDataset(
        lmdb_path=lmdb_path,
        use_percentile_norm=bool(dataset_cfg.get("renormalize", True)),
    )


def build_postprocessor_from_config(
    config: Dict[str, Any],
    *,
    for_eval: bool = False,
) -> Flow2MaskPostprocessor:
    post_cfg = config.get("postprocess", {})
    niter = int(post_cfg.get("niter", 1000))
    if for_eval:
        niter = int(post_cfg.get("eval_niter", niter))
    return Flow2MaskPostprocessor(
        PostprocessConfig(
            cellprob_threshold=float(post_cfg.get("cellprob_threshold", 0.0)),
            flow_threshold=float(post_cfg.get("flow_threshold", 0.4)),
            niter=niter,
            min_size=int(post_cfg.get("min_size", 15)),
            interp=bool(post_cfg.get("interp", True)),
            resample=bool(post_cfg.get("resample", True)),
            restore_to_original=bool(post_cfg.get("restore_to_original", True)),
        )
    )


def _build_inference_config(
    config: Dict[str, Any],
    *,
    for_eval: bool = False,
) -> InferenceConfig:
    infer_cfg = config.get("inference", {})
    model_cfg = config.get("model", {})
    tta_directive = tuple(infer_cfg.get("tta_directive", ["flow_pred"]))
    return InferenceConfig(
        tile_size=int(infer_cfg.get("tile_size", model_cfg.get("image_size", 1024))),
        tile_overlap=float(infer_cfg.get("tile_overlap", 0.1)),
        tile_batch_size=int(infer_cfg.get("tile_batch_size", 1)),
        use_percentile_norm=bool(infer_cfg.get("use_percentile_norm", not for_eval)),
        patch_size=int(model_cfg.get("patch_size", 16)),
        pad_value=float(config.get("preprocess", {}).get("pad_value", 0.0)),
        tta=bool(infer_cfg.get("tta", for_eval)),
        tta_directive=tta_directive,
        amp_enabled=bool(infer_cfg.get("amp_enabled", False)),
        amp_dtype=str(infer_cfg.get("amp_dtype", "bfloat16")),
    )


def build_predictor_from_config(
    config: Dict[str, Any],
    checkpoint: str | Path | None = None,
    device: str | None = None,
) -> CellposeDINOPredictor:
    model = build_model_from_config(config)
    if checkpoint is not None:
        model.load_state_dict(load_model_state_dict(checkpoint), strict=True)
    postprocessor = build_postprocessor_from_config(config)
    return CellposeDINOPredictor(
        model=model,
        postprocessor=postprocessor,
        config=_build_inference_config(config, for_eval=False),
        device=device,
    )
