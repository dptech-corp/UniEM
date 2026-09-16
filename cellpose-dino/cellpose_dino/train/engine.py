from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..config import (
    build_loss_from_config,
    build_model_from_config,
    build_optimizer_from_config,
    build_postprocessor_from_config,
    build_train_dataset_from_config,
    save_config_snapshot,
)
from ..dataset import collate_lmdb_batch
from ..postprocess.dynamics import labels_to_flows
from ..evaluation.lmdb_eval import build_predictor_from_model
from ..evaluation.metrics import write_eval_csvs
from .checkpoint import load_checkpoint, save_checkpoint
from .dist import (
    broadcast_float_dict,
    gather_eval_records_via_files,
    is_main_process,
    reduce_dict,
    unwrap_model,
)
from .scheduler import build_scheduler_from_config


class _InfiniteIterator:
    def __init__(self, loader: DataLoader, sampler: DistributedSampler | None):
        self.loader = loader
        self.sampler = sampler
        self.epoch = 0
        self._iterator: Iterator | None = None
        self._reset()

    def _reset(self) -> None:
        if self.sampler is not None:
            self.sampler.set_epoch(self.epoch)
        self._iterator = iter(self.loader)

    def __next__(self) -> dict[str, Any]:
        assert self._iterator is not None
        try:
            return next(self._iterator)
        except StopIteration:
            self.epoch += 1
            self._reset()
            return next(self._iterator)


class Trainer:
    def __init__(self, config: dict[str, Any], is_ddp: bool, local_rank: int, rank: int, world_size: int):
        self.config = config
        self.is_ddp = is_ddp
        self.local_rank = local_rank
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        train_cfg = config.get("train", {})
        solver_cfg = config.get("solver", {})
        self.max_iter = int(solver_cfg["max_iter"])
        self.log_period = int(train_cfg.get("log_period", 20))
        self.eval_period = int(train_cfg.get("eval_period", 0))
        self.checkpoint_period = int(train_cfg.get("checkpoint_period", 5000))
        self.output_dir = Path(config.get("output_dir", "./output"))
        self.amp_enabled = bool(solver_cfg.get("amp_enabled", False))
        self.amp_dtype = torch.float16 if solver_cfg.get("amp_dtype", "float16") == "float16" else torch.bfloat16
        self.clip_grad_enabled = bool(solver_cfg.get("clip_grad_enabled", False))
        self.clip_grad_norm = float(solver_cfg.get("clip_grad_norm", 0.0))

        if is_main_process(rank):
            self.output_dir.mkdir(parents=True, exist_ok=True)
            config_path = save_config_snapshot(self.config, self.output_dir)
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(message)s",
                handlers=[
                    logging.StreamHandler(),
                    logging.FileHandler(self.output_dir / "train.log"),
                ],
            )
            logging.getLogger("cellpose_dino.train").info("Saved config snapshot: %s", config_path)
        self.logger = logging.getLogger("cellpose_dino.train")

        self._build_data()
        self._build_model_and_optim()
        self.start_iter = 0
        self.scaler = GradScaler(enabled=self.amp_enabled and self.device.type == "cuda")
        self._last_saved_step: int | None = None

    def _build_data(self) -> None:
        train_cfg = self.config.get("train", {})
        batch_size_total = int(train_cfg["batch_size_total"])
        if batch_size_total % self.world_size != 0:
            raise ValueError(
                f"train.batch_size_total={batch_size_total} must be divisible by world_size={self.world_size}"
            )
        per_gpu_batch = batch_size_total // self.world_size
        num_workers = int(train_cfg.get("num_workers", 4))

        self.train_dataset = build_train_dataset_from_config(self.config)
        dataset_cfg = self.config.get("dataset", {})
        self.recompute_flow_after_crop = bool(dataset_cfg.get("recompute_flow_after_crop", True))

        self.eval_dataset = None
        if self.eval_period > 0:
            from ..evaluation.lmdb_eval import LMDBRawEvalDataset

            eval_lmdb_path = dataset_cfg.get("eval_lmdb_path")
            if eval_lmdb_path is None:
                raise KeyError("dataset.eval_lmdb_path is required when train.eval_period > 0")
            self.eval_dataset = LMDBRawEvalDataset(
                lmdb_path=eval_lmdb_path,
                use_percentile_norm=bool(dataset_cfg.get("renormalize", True)),
            )
            self.postprocessor = build_postprocessor_from_config(self.config)

        self.train_sampler = DistributedSampler(self.train_dataset, shuffle=True) if self.is_ddp else None

        loader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "collate_fn": collate_lmdb_batch,
            "drop_last": True,
        }
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = int(train_cfg.get("prefetch_factor", 2))

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=per_gpu_batch,
            shuffle=self.train_sampler is None,
            sampler=self.train_sampler,
            **loader_kwargs,
        )
        self.train_iter = _InfiniteIterator(self.train_loader, self.train_sampler)

    def _build_model_and_optim(self) -> None:
        self.model = build_model_from_config(self.config).to(self.device)
        self.criterion = build_loss_from_config(self.config).to(self.device)
        self.optimizer = build_optimizer_from_config(self.config, self.model)
        self.scheduler = build_scheduler_from_config(self.optimizer, self.config["solver"])

        if self.is_ddp:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                output_device=self.local_rank if self.device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=bool(self.config.get("train", {}).get("find_unused_parameters", False)),
            )

    def maybe_resume(self, resume_path: str | None) -> None:
        if not resume_path:
            return
        payload = load_checkpoint(
            resume_path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            map_location=self.device,
        )
        self.start_iter = int(payload.get("iteration", 0)) + 1
        self._last_saved_step = self.start_iter
        if is_main_process(self.rank):
            self.logger.info("Resumed from %s at iteration %d", resume_path, self.start_iter)

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        out = {
            "pixel_values": batch["pixel_values"].to(self.device, non_blocking=True),
            "flow_gt": batch["flow_gt"].to(self.device, non_blocking=True),
            "mask_gt": batch["mask_gt"].to(self.device, non_blocking=True),
        }
        if batch.get("ignore_mask") is not None:
            out["ignore_mask"] = batch["ignore_mask"].to(self.device, non_blocking=True)
        if batch.get("instance_mask") is not None:
            out["instance_mask"] = batch["instance_mask"].to(self.device, non_blocking=True)
        return out

    @torch.no_grad()
    def _maybe_recompute_flow_gt(self, batch_t: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if not self.recompute_flow_after_crop or batch.get("instance_mask") is None:
            return batch_t
        metas = batch.get("meta", [])
        if not any(meta.get("needs_flow_recompute", False) for meta in metas):
            return batch_t
        use_gpu = self.device.type == "cuda"
        for i, meta in enumerate(metas):
            if not meta.get("needs_flow_recompute", False):
                continue
            mask_np = batch_t["instance_mask"][i].cpu().numpy().astype(np.int32)
            flow_np = labels_to_flows(
                mask_np[None, ...],
                use_gpu=use_gpu,
                device=self.device,
            )[0][2:]
            batch_t["flow_gt"][i] = torch.as_tensor(flow_np, device=self.device, dtype=batch_t["flow_gt"].dtype)
        return batch_t

    def _compute_losses(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mask_gt = batch["mask_gt"]
        if batch.get("ignore_mask") is not None:
            valid = (batch["ignore_mask"] <= 0.5).float()
            mask_gt = mask_gt * valid
        losses = self.criterion(outputs["flow_pred"], outputs["prob_pred"], batch["flow_gt"], mask_gt)
        losses["total_loss"] = losses["flow_loss"] + losses["prob_loss"]
        return losses

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        self.model.train()
        batch_t = self._move_batch(batch)
        batch_t = self._maybe_recompute_flow_gt(batch_t, batch)
        self.optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=self.amp_enabled and self.device.type == "cuda", dtype=self.amp_dtype):
            outputs = self.model(batch_t["pixel_values"])
            losses = self._compute_losses(outputs, batch_t)
            total_loss = losses["total_loss"]

        if self.scaler.is_enabled():
            self.scaler.scale(total_loss).backward()
            if self.clip_grad_enabled and self.clip_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(unwrap_model(self.model).parameters(), self.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            if self.clip_grad_enabled and self.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(unwrap_model(self.model).parameters(), self.clip_grad_norm)
            self.optimizer.step()

        self.scheduler.step()
        return {key: float(value.detach().item()) for key, value in losses.items()}

    def _offload_optimizer_state(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in list(state.items()):
                if isinstance(value, torch.Tensor):
                    state[key] = value.cpu()

    def _restore_optimizer_state(self) -> None:
        for state in self.optimizer.state.values():
            for key, value in list(state.items()):
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(self.device, non_blocking=True)

    def _eval_shard_indices(self) -> list[int]:
        if self.eval_dataset is None:
            return []
        indices = list(range(len(self.eval_dataset)))
        eval_on_main_only = bool(self.config.get("train", {}).get("eval_on_main_only", False))
        if self.is_ddp and not eval_on_main_only:
            indices = indices[self.rank :: self.world_size]
        elif self.is_ddp and eval_on_main_only and self.rank != 0:
            return []
        return indices

    @torch.no_grad()
    def _run_eval_shard(self) -> list[dict[str, Any]]:
        from ..evaluation.metrics import compute_instance_metrics

        indices = self._eval_shard_indices()
        if not indices:
            return []

        model = unwrap_model(self.model)
        predictor = build_predictor_from_model(
            model=model,
            postprocessor=self.postprocessor,
            config=self.config,
            device=self.device,
            for_eval=True,
        )

        log_period = int(self.config.get("train", {}).get("eval_log_period", 20))
        local_records: list[dict[str, Any]] = []
        for step, idx in enumerate(indices, start=1):
            sample = self.eval_dataset[idx]
            result = predictor.predict_normalized(sample["image"])
            pred_mask = result["instance_mask"]
            gt_mask = sample["gt_mask"]
            if pred_mask.shape[:2] != gt_mask.shape[:2]:
                raise ValueError(
                    f"Prediction size {pred_mask.shape[:2]} != GT size {gt_mask.shape[:2]} "
                    f"for {sample['file_name']}"
                )
            metrics = compute_instance_metrics(pred_mask, gt_mask)
            local_records.append(
                {
                    "image_name": sample["image_name"],
                    "scene": sample["scene"],
                    **metrics,
                }
            )
            if step % log_period == 0 or step == len(indices):
                self.logger.info(
                    "eval rank=%d progress %d/%d latest=%s ap50=%.4f",
                    self.rank,
                    step,
                    len(indices),
                    sample["image_name"],
                    metrics["ap50"],
                )
        return local_records

    @torch.no_grad()
    def evaluate(self, iteration: int) -> dict[str, float]:
        metric_keys = ("ap50", "pq50", "ap70", "pq70", "ap90", "pq90")
        summary = {key: 0.0 for key in metric_keys}

        if self.is_ddp:
            dist.barrier()

        was_training = self.model.training
        self.model.eval()
        if self.device.type == "cuda":
            self._offload_optimizer_state()
            torch.cuda.empty_cache()

        try:
            local_records = self._run_eval_shard()
            if self.is_ddp:
                gather_dir = self.output_dir / f".eval_gather_{iteration + 1:07d}"
                records = gather_eval_records_via_files(
                    local_records,
                    gather_dir=gather_dir,
                    rank=self.rank,
                    world_size=self.world_size,
                )
            else:
                records = local_records

            if records:
                for key in summary:
                    summary[key] = float(np.mean([record[key] for record in records]))

            if self.is_ddp:
                summary = broadcast_float_dict(summary, self.device, src=0)

            if is_main_process(self.rank):
                eval_dir = self.output_dir / f"eval_iter_{iteration + 1:07d}"
                if records:
                    csv_paths = write_eval_csvs(records, eval_dir)
                    self.logger.info("Saved eval csvs: %s", ", ".join(str(p) for p in csv_paths))
                self.logger.info(
                    "eval iter=%d ap50=%.4f pq50=%.4f ap70=%.4f pq70=%.4f ap90=%.4f pq90=%.4f",
                    iteration,
                    summary["ap50"],
                    summary["pq50"],
                    summary["ap70"],
                    summary["pq70"],
                    summary["ap90"],
                    summary["pq90"],
                )
        finally:
            if self.device.type == "cuda":
                self._restore_optimizer_state()
                torch.cuda.empty_cache()
            if was_training:
                self.model.train()
            if self.is_ddp:
                dist.barrier()

        return summary

    def save(self, iteration: int) -> None:
        if not is_main_process(self.rank):
            return
        step = iteration + 1
        path = self.output_dir / f"checkpoint-{step}"
        saved_path = save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            iteration=iteration,
            config=self.config,
            scaler=self.scaler,
        )
        self._last_saved_step = step
        self.logger.info("Saved checkpoint: %s", saved_path)

    def train(self, resume_path: str | None = None) -> None:
        self.maybe_resume(resume_path)
        if is_main_process(self.rank):
            self.logger.info(
                "Start training: world_size=%d train_samples=%d eval_samples=%d max_iter=%d",
                self.world_size,
                len(self.train_dataset),
                len(self.eval_dataset) if self.eval_dataset is not None else 0,
                self.max_iter,
            )

        start_time = time.time()
        for iteration in range(self.start_iter, self.max_iter):
            batch = next(self.train_iter)
            metrics = self.train_step(batch)
            metrics = reduce_dict(metrics, self.device)

            if is_main_process(self.rank) and (
                iteration % self.log_period == 0 or iteration == self.max_iter - 1
            ):
                lr = self.optimizer.param_groups[0]["lr"]
                elapsed = time.time() - start_time
                self.logger.info(
                    "iter=%d/%d lr=%.6e flow=%.6f prob=%.6f total=%.6f elapsed=%.1fs",
                    iteration,
                    self.max_iter - 1,
                    lr,
                    metrics["flow_loss"],
                    metrics["prob_loss"],
                    metrics["total_loss"],
                    elapsed,
                )

            if (iteration + 1) % self.checkpoint_period == 0:
                self.save(iteration)
                if self.is_ddp:
                    dist.barrier()

            if self.eval_period > 0 and (iteration + 1) % self.eval_period == 0:
                if self.is_ddp:
                    dist.barrier()
                eval_metrics = self.evaluate(iteration)
                if self.is_ddp:
                    dist.barrier()
                if is_main_process(self.rank) and eval_metrics:
                    self.logger.info(
                        "eval summary iter=%d ap50=%.4f pq50=%.4f",
                        iteration,
                        eval_metrics.get("ap50", 0.0),
                        eval_metrics.get("pq50", 0.0),
                    )
                if self.is_ddp:
                    dist.barrier()

        if self.max_iter > 0 and self._last_saved_step != self.max_iter:
            self.save(self.max_iter - 1)
        if self.is_ddp:
            dist.barrier()
        if is_main_process(self.rank):
            self.logger.info("Training finished.")
