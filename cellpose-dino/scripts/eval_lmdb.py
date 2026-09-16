#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.distributed as dist

from cellpose_dino.config import (
    build_model_from_config,
    build_postprocessor_from_config,
    load_yaml_config,
)
from cellpose_dino.evaluation.lmdb_eval import LMDBRawEvalDataset, build_predictor_from_model, evaluate_lmdb_inference
from cellpose_dino.train.checkpoint import load_model_state_dict
from cellpose_dino.evaluation.metrics import write_eval_csvs
from cellpose_dino.train.dist import (
    cleanup_distributed,
    gather_eval_records_via_files,
    setup_distributed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CellposeDINO on one LMDB with inference pipeline.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Flush per-image CSV every N evaluated samples",
    )
    parser.add_argument("--log-period", type=int, default=10, help="Log progress every N samples")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    is_ddp, local_rank, world_size, rank = setup_distributed()
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s %(levelname)s [rank={rank}] %(message)s",
    )

    try:
        config = load_yaml_config(args.config)
        dataset_cfg = config.get("dataset", {})
        lmdb_path = dataset_cfg.get("eval_lmdb_path")
        if lmdb_path is None:
            raise KeyError("dataset.eval_lmdb_path is required")

        if is_ddp and torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        model = build_model_from_config(config)
        model.load_state_dict(load_model_state_dict(args.checkpoint), strict=True)
        postprocessor = build_postprocessor_from_config(config)
        predictor = build_predictor_from_model(model, postprocessor, config, device, for_eval=True)

        dataset = LMDBRawEvalDataset(
            lmdb_path=lmdb_path,
            use_percentile_norm=bool(dataset_cfg.get("renormalize", True)),
        )
        indices = list(range(len(dataset)))
        if args.max_samples > 0:
            indices = indices[: args.max_samples]
        local_indices = indices[rank::world_size] if is_ddp else indices

        output_dir = Path(args.output)
        local_output_dir = output_dir / f"rank_{rank:04d}" if is_ddp else output_dir
        logging.info(
            "evaluation shard: local=%d total=%d world_size=%d device=%s",
            len(local_indices),
            len(indices),
            world_size,
            device,
        )
        result = evaluate_lmdb_inference(
            predictor,
            dataset,
            local_output_dir,
            indices=local_indices,
            batch_size=max(1, args.batch_size),
            log_period=max(1, args.log_period),
        )

        if is_ddp:
            records = gather_eval_records_via_files(
                result["records"],
                gather_dir=output_dir / ".ddp_gather",
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:
                records.sort(key=lambda record: int(record["lmdb_idx"]))
                write_eval_csvs(records, output_dir)
                metric_keys = ("ap50", "pq50", "ap70", "pq70", "ap90", "pq90")
                summary = {
                    key: sum(float(record[key]) for record in records) / max(1, len(records))
                    for key in metric_keys
                }
                print(
                    f"evaluated {len(records)} samples with {world_size} ranks, "
                    f"csv saved to {output_dir.resolve()} | "
                    f"ap50={summary['ap50']:.4f} pq50={summary['pq50']:.4f}"
                )
        else:
            summary = result["summary"]
            print(
                f"evaluated {result['count']} samples, "
                f"csv saved to {output_dir.resolve()} | "
                f"ap50={summary['ap50']:.4f} pq50={summary['pq50']:.4f}"
            )
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
