#!/usr/bin/env python
"""Qualitative evaluation sampler for paired fluorescence Z-Image checkpoints.

Each prompt produces a joint Branch-A/Branch-B sample through ``generate_pair``.
The default metadata maps Branch A to truth and Branch B to detection.  A
contact sheet places one real pair before the generated pairs for each class.

By default every sample receives a seed from system entropy.  The selected
seeds are persisted in ``sampling_plan.json`` so an interrupted round can be
resumed exactly without making the completed and missing files inconsistent.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from tqdm.auto import tqdm

_PROJECT_DIR = Path(__file__).resolve().parents[2]
_ZIMAGE_SRC = str(_PROJECT_DIR / "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from utils import load_from_local_dir, set_attention_backend  # noqa: E402
from src_pair.pipeline import PairTANs, PairZImageTransformer, generate_pair  # noqa: E402
from src_pair.training import attach_pair_lora, load_pair_adapters  # noqa: E402
from scripts.sample.make_viscat import build_pair_viscat  # noqa: E402


DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/z-image-base"
DEFAULT_DATA_ROOT = "/instrument/micro_img/users/chenjiatian/data"
DEFAULT_JSONL = (
    "/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/"
    "data_info/0730fluorescence_pairs.jsonl"
)
DEFAULT_IMAGE_LORA = (
    _PROJECT_DIR / "outputs" / "lora_zimage_fluorescence_classtag_v1" / "lora_adapter"
)
DEFAULT_NEGATIVE_PROMPT = "low quality, blurry, distorted, watermark, text overlay"
DEFAULT_FONT = _PROJECT_DIR / "fonts" / "NotoSerifCJKsc-Regular.otf"
DEFAULT_TAN_TARGET_IDS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27)
REQUIRED_CHECKPOINT_FILES = (
    "pair_lora_config.json",
    "transformer_a_lora/lora_weights.pth",
    "transformer_b_lora/lora_weights.pth",
    "pair_tans/config.json",
    "pair_tans/pair_tans.pth",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate qualitative truth/detection pairs from a pair checkpoint."
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument(
        "--pretrained_image_lora",
        default=str(DEFAULT_IMAGE_LORA),
        help="Single-image fluorescence LoRA merged into the shared base before pair adapters. Empty disables it.",
    )
    parser.add_argument("--jsonl_path", default=DEFAULT_JSONL)
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--caption_field", default="class_tag")
    parser.add_argument("--image_a_field", default="image_a")
    parser.add_argument("--image_b_field", default="image_b")
    parser.add_argument("--branch_a_label", default="truth")
    parser.add_argument("--branch_b_label", default="detection")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--tan_target_ids",
        type=int,
        nargs="+",
        default=list(DEFAULT_TAN_TARGET_IDS),
    )

    parser.add_argument("--samples_per_prompt", type=int, default=2)
    parser.add_argument("--max_prompts", type=int, default=0, help="0 evaluates all prompts.")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="Negative selects independent system-random seeds; non-negative uses seed + sample index.",
    )
    parser.add_argument(
        "--cfg_normalization",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--share_initial_noise", action="store_true")
    parser.add_argument("--disable_tan", action="store_true")
    parser.add_argument("--disable_i2t_attention_sharing", action="store_true")
    parser.add_argument("--contact_sheet_thumb", type=int, default=224)
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate metadata/checkpoint and create the sampling plan without loading models.",
    )
    args = parser.parse_args()
    if args.samples_per_prompt <= 0:
        parser.error("--samples_per_prompt must be positive.")
    if args.max_prompts < 0:
        parser.error("--max_prompts must be non-negative.")
    if args.resolution <= 0 or args.resolution % 16:
        parser.error("--resolution must be a positive multiple of 16.")
    if args.num_inference_steps <= 0:
        parser.error("--num_inference_steps must be positive.")
    return args


def _resolve_data_path(data_root: str, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(data_root) / path
    return path.resolve()


def _slugify(text: str, fallback_index: int) -> str:
    values = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = chunk.split(":", 1)[1] if ":" in chunk else chunk
        value = re.sub(r"[^0-9A-Za-z]+", "-", value.strip()).strip("-")
        if value:
            values.append(value)
    slug = "_".join(values)
    return slug[:120] if slug else f"prompt-{fallback_index:03d}"


def _read_prompt_groups(args: argparse.Namespace) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    with open(args.jsonl_path, encoding="utf-8") as metadata_file:
        for line_number, line in enumerate(metadata_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            caption = str(record.get(args.caption_field, "")).strip()
            if not caption:
                raise ValueError(
                    f"Missing {args.caption_field!r} at {args.jsonl_path}:{line_number}."
                )
            groups.setdefault(caption, []).append(record)
    if not groups:
        raise ValueError(f"No records found in {args.jsonl_path}.")

    prompts = []
    for prompt_index, caption in enumerate(sorted(groups)):
        records = sorted(
            groups[caption],
            key=lambda item: str(item.get(args.image_a_field, "")),
        )
        reference = records[0]
        reference_a = _resolve_data_path(
            args.data_root, str(reference[args.image_a_field])
        )
        reference_b = _resolve_data_path(
            args.data_root, str(reference[args.image_b_field])
        )
        for branch, path in (("A", reference_a), ("B", reference_b)):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Reference branch {branch} image does not exist: {path}"
                )
        prompts.append(
            {
                "prompt_index": prompt_index,
                "text": caption,
                "slug": _slugify(caption, prompt_index),
                "train_count": len(records),
                "reference_a": str(reference_a),
                "reference_b": str(reference_b),
            }
        )
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]
    return prompts


def _validate_checkpoint(checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    missing = [
        str(checkpoint_path / relative)
        for relative in REQUIRED_CHECKPOINT_FILES
        if not (checkpoint_path / relative).is_file()
        or (checkpoint_path / relative).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            "Incomplete pair checkpoint; missing or empty files:\n  "
            + "\n  ".join(missing)
        )
    with open(checkpoint_path / "pair_lora_config.json", encoding="utf-8") as file:
        lora_config = json.load(file)
    with open(checkpoint_path / "pair_tans" / "config.json", encoding="utf-8") as file:
        tan_config = json.load(file)
    return lora_config, tan_config


def _load_or_create_plan(
    args: argparse.Namespace,
    prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "sampling_plan.json"
    if plan_path.is_file():
        with open(plan_path, encoding="utf-8") as file:
            plan = json.load(file)
        expected_texts = [prompt["text"] for prompt in prompts]
        actual_texts = [prompt["text"] for prompt in plan.get("prompts", [])]
        if expected_texts != actual_texts:
            raise ValueError(
                f"Existing {plan_path} was built from a different prompt set."
            )
        if plan.get("samples_per_prompt") != args.samples_per_prompt:
            raise ValueError(
                f"Existing {plan_path} uses samples_per_prompt="
                f"{plan.get('samples_per_prompt')}, requested {args.samples_per_prompt}."
            )
        return plan

    samples = []
    for prompt in prompts:
        for sample_index in range(args.samples_per_prompt):
            global_index = len(samples)
            sample_seed = (
                secrets.randbits(63)
                if args.seed < 0
                else int(args.seed) + global_index
            )
            prefix = f"{prompt['slug']}/{sample_index:02d}"
            samples.append(
                {
                    "global_index": global_index,
                    "prompt_index": prompt["prompt_index"],
                    "sample_index": sample_index,
                    "text": prompt["text"],
                    "seed": sample_seed,
                    "output_a": f"{prefix}_{args.branch_a_label}.png",
                    "output_b": f"{prefix}_{args.branch_b_label}.png",
                }
            )
    plan = {
        "version": 1,
        "checkpoint_path": str(Path(args.checkpoint_path).resolve()),
        "random_seed_mode": args.seed < 0,
        "requested_seed": args.seed,
        "branch_a_label": args.branch_a_label,
        "branch_b_label": args.branch_b_label,
        "samples_per_prompt": args.samples_per_prompt,
        "prompts": prompts,
        "samples": samples,
    }
    with open(plan_path, "w", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2)
    return plan


@torch.inference_mode()
def _encode_texts(
    tokenizer,
    text_encoder,
    texts: list[str],
    max_sequence_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded: dict[str, torch.Tensor] = {}
    for text in tqdm(texts, desc="Encoding eval prompts"):
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = tokenizer(
            [formatted],
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device).bool()
        hidden = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        ).hidden_states[-2]
        encoded[text] = hidden[0][attention_mask[0]].detach().to("cpu")
    return encoded


def _resolve_peft_adapter(path: str) -> Path | None:
    if not path.strip():
        return None
    candidate = Path(path).resolve()
    if (candidate / "adapter_config.json").is_file():
        return candidate
    nested = candidate / "lora_adapter"
    if (nested / "adapter_config.json").is_file():
        return nested
    raise FileNotFoundError(
        f"No adapter_config.json found in {candidate} or {nested}."
    )


def _merge_image_lora(transformer, adapter_path: str):
    resolved = _resolve_peft_adapter(adapter_path)
    if resolved is None:
        print("Shared image LoRA: disabled", flush=True)
        return transformer
    print(f"Merging shared image LoRA: {resolved}", flush=True)
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(
        transformer,
        str(resolved),
        is_trainable=False,
    )
    transformer = peft_model.merge_and_unload()
    transformer.requires_grad_(False)
    del peft_model
    gc.collect()
    return transformer


def _assemble_pair_model(
    transformer,
    checkpoint_path: Path,
    lora_config: dict[str, Any],
    tan_config: dict[str, Any],
    target_ids: list[int],
) -> PairZImageTransformer:
    if len(target_ids) != int(tan_config["num_tan_layers"]):
        raise ValueError(
            f"tan_target_ids has {len(target_ids)} entries, but checkpoint Pair-TAN "
            f"has {tan_config['num_tan_layers']} layers."
        )
    transformer = attach_pair_lora(
        transformer,
        rank=int(lora_config["rank"]),
        alpha=float(lora_config["alpha"]),
        dropout=float(lora_config.get("dropout", 0.0)),
        target_modules=lora_config["target_modules"],
    )
    pair_tans = PairTANs(**tan_config)
    pair_model = PairZImageTransformer(
        transformer=transformer,
        pair_tans=pair_tans,
        target_ids=target_ids,
    )
    load_pair_adapters(pair_model, str(checkpoint_path))
    pair_model.requires_grad_(False)
    pair_model.eval()
    return pair_model


def _load_runtime(
    args: argparse.Namespace,
    plan: dict[str, Any],
    lora_config: dict[str, Any],
    tan_config: dict[str, Any],
    device: torch.device,
):
    print("Loading Z-Image components on CPU...", flush=True)
    components = load_from_local_dir(
        args.model_path,
        device="cpu",
        dtype=torch.bfloat16,
    )
    set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

    text_encoder = components.pop("text_encoder")
    tokenizer = components.pop("tokenizer")
    text_encoder.to(device).eval()
    texts = [prompt["text"] for prompt in plan["prompts"]]
    if args.guidance_scale > 1.0:
        texts.append(args.negative_prompt)
    embeddings = _encode_texts(
        tokenizer,
        text_encoder,
        list(dict.fromkeys(texts)),
        args.max_sequence_length,
        device,
    )
    del text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    transformer = components.pop("transformer")
    transformer = _merge_image_lora(transformer, args.pretrained_image_lora)
    pair_model = _assemble_pair_model(
        transformer,
        Path(args.checkpoint_path),
        lora_config,
        tan_config,
        args.tan_target_ids,
    )
    # Training keeps adapters in fp32 for optimizer stability. Inference does
    # not need that copy and casting them to bf16 saves substantial 4090 VRAM.
    pair_model.to(device=device, dtype=torch.bfloat16)

    vae = components.pop("vae")
    vae.to(device=device, dtype=torch.float32).eval()
    scheduler = components.pop("scheduler")
    components.clear()
    gc.collect()
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated(device) / (1024**3)
    print(f"Pair runtime ready; CUDA allocated={allocated:.2f} GiB", flush=True)
    return pair_model, vae, scheduler, embeddings


def _generate_samples(
    args: argparse.Namespace,
    plan: dict[str, Any],
    lora_config: dict[str, Any],
    tan_config: dict[str, Any],
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pair evaluation.")
    device = torch.device("cuda:0")
    image_dir = Path(args.output_dir) / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        sample
        for sample in plan["samples"]
        if not (image_dir / sample["output_a"]).is_file()
        or not (image_dir / sample["output_b"]).is_file()
    ]
    print(
        f"Pair samples: {len(todo)} pending / {len(plan['samples'])} total; "
        f"random_seed_mode={plan['random_seed_mode']}",
        flush=True,
    )
    if not todo:
        return

    pair_model, vae, scheduler, embeddings = _load_runtime(
        args, plan, lora_config, tan_config, device
    )
    try:
        for sample in tqdm(todo, desc="Generating fluorescence pairs"):
            generator = torch.Generator(device=device).manual_seed(int(sample["seed"]))
            positive = [embeddings[sample["text"]]]
            negative = (
                [embeddings[args.negative_prompt]]
                if args.guidance_scale > 1.0
                else None
            )
            result = generate_pair(
                pair_transformer=pair_model,
                vae=vae,
                text_encoder=None,
                tokenizer=None,
                scheduler=scheduler,
                prompt=sample["text"],
                height=args.resolution,
                width=args.resolution,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=args.negative_prompt,
                generator=generator,
                cfg_normalization=args.cfg_normalization,
                max_sequence_length=args.max_sequence_length,
                sequential_cfg=True,
                use_tan=not args.disable_tan,
                use_i2t_attention_sharing=(
                    not args.disable_i2t_attention_sharing
                ),
                share_initial_noise=args.share_initial_noise,
                precomputed_cap_feats=positive,
                precomputed_neg_cap_feats=negative,
            )
            path_a = image_dir / sample["output_a"]
            path_b = image_dir / sample["output_b"]
            path_a.parent.mkdir(parents=True, exist_ok=True)
            path_b.parent.mkdir(parents=True, exist_ok=True)
            result["branch_a"][0].save(path_a)
            result["branch_b"][0].save(path_b)
            del result
            torch.cuda.empty_cache()
    finally:
        del pair_model, vae, scheduler, embeddings
        gc.collect()
        torch.cuda.empty_cache()


def _fit_image(path: Path, thumb: int):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.fit(image.convert("RGB"), (thumb, thumb))


def _build_contact_sheet(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    thumb = args.contact_sheet_thumb
    if thumb <= 0:
        return
    from PIL import Image, ImageDraw, ImageFont

    prompts = plan["prompts"]
    samples_by_prompt: dict[int, list[dict[str, Any]]] = {}
    for sample in plan["samples"]:
        samples_by_prompt.setdefault(sample["prompt_index"], []).append(sample)

    label_width, pad, header_height = 360, 6, 64
    columns = 2 + 2 * args.samples_per_prompt
    sheet_width = label_width + columns * (thumb + pad) + pad
    sheet_height = header_height + len(prompts) * (thumb + pad) + pad
    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(str(DEFAULT_FONT), 15)
        header_font = ImageFont.truetype(str(DEFAULT_FONT), 19)
    except Exception:
        font = header_font = ImageFont.load_default()

    header_labels = [f"real {args.branch_a_label}", f"real {args.branch_b_label}"]
    for sample_index in range(args.samples_per_prompt):
        header_labels.extend(
            [
                f"gen {args.branch_a_label} #{sample_index}",
                f"gen {args.branch_b_label} #{sample_index}",
            ]
        )
    draw.text(
        (pad, 8),
        f"{Path(args.checkpoint_path).name} | "
        f"{'random diverse seeds' if plan['random_seed_mode'] else f'fixed seed {args.seed}'} | "
        f"CFG={args.guidance_scale:g}, steps={args.num_inference_steps}",
        fill="black",
        font=header_font,
    )
    for column, label in enumerate(header_labels):
        x = label_width + column * (thumb + pad)
        draw.text((x + 3, 38), label, fill="black", font=font)

    image_dir = Path(args.output_dir) / "images"
    for row, prompt in enumerate(prompts):
        y = header_height + row * (thumb + pad)
        lines = [chunk.strip() for chunk in prompt["text"].split(";") if chunk.strip()]
        label = "\n".join(lines[:4]) + f"\ntrain pairs: {prompt['train_count']}"
        draw.multiline_text((pad, y + 4), label, fill="black", font=font, spacing=4)
        paths = [Path(prompt["reference_a"]), Path(prompt["reference_b"])]
        for sample in sorted(
            samples_by_prompt.get(prompt["prompt_index"], []),
            key=lambda item: item["sample_index"],
        ):
            paths.extend([image_dir / sample["output_a"], image_dir / sample["output_b"]])
        for column, path in enumerate(paths):
            x = label_width + column * (thumb + pad)
            if path.is_file():
                sheet.paste(_fit_image(path, thumb), (x, y))
            else:
                draw.rectangle((x, y, x + thumb, y + thumb), outline="red", width=3)
                draw.text((x + 8, y + 8), "MISSING", fill="red", font=font)

    output_path = Path(args.output_dir) / "contact_sheet.png"
    sheet.save(output_path)
    print(f"Contact sheet: {output_path}", flush=True)


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).resolve()
    args.checkpoint_path = str(checkpoint_path)
    lora_config, tan_config = _validate_checkpoint(checkpoint_path)
    prompts = _read_prompt_groups(args)
    plan = _load_or_create_plan(args, prompts)
    print(
        f"Validated {len(prompts)} prompts, {len(plan['samples'])} generated pairs; "
        f"checkpoint={checkpoint_path}",
        flush=True,
    )
    if args.validate_only:
        print("Validation-only mode: model loading skipped.", flush=True)
        return
    _generate_samples(args, plan, lora_config, tan_config)
    _build_contact_sheet(args, plan)
    viscat_count, viscat_missing = build_pair_viscat(
        Path(args.output_dir),
        panel=512,
        out_name="viscat",
    )
    print(f"Viscat: {viscat_count} panels -> {Path(args.output_dir) / 'viscat'}", flush=True)
    if viscat_missing:
        raise RuntimeError(
            f"Viscat is incomplete: {len(viscat_missing)} generated branch images are missing."
        )
    (Path(args.output_dir) / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(f"Done: {args.output_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
