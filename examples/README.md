# Inference examples

TIDE and ControlNet use one JSONL format and the same input files. Both read the
`text` prompt field by default.

| File | Contents |
| --- | --- |
| [prompts.jsonl](prompts.jsonl) | Complete set: 2,909 records across 58 categories |
| [demo.jsonl](demo.jsonl) | Four records selected from the complete set |
| [manifest.json](manifest.json) | Source filename, SHA-256, counts, and selected record indices |

The complete file is an unchanged copy of `sd_prompt_gemini_v3.jsonl`.
The demo takes the first record from each of four evenly spaced categories after
sorting category names. These are small execution examples, not a quantitative
evaluation subset.

Each line has this format:

```jsonl
{"file_name": "particles/sample.png", "text": "SEM image of spherical particles."}
```

`file_name` is a relative output/category identifier. It does not need to name
an existing image for these generation workflows. Install the environments and
download model weights using the component READMEs before running the commands.
Start each model's example from the repository root.

## TIDE demo

```bash
cd Z-Image-tide
conda activate zimage
JSONL_PATH=../examples/demo.jsonl \
OUTPUT_DIR=./outputs/demo_tide \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 NUM_GPUS=1 SEED=42 \
bash scripts/sample/sample_uni_post_zimage.sh
```

No `PROMPT_FIELD` override is needed: its default is `text`.
Expected outputs under `Z-Image-tide/outputs/demo_tide/`:

- `gen_tide_image/`: generated microscopy images.
- `gen_tide_depth/`: generated structural maps.
- `gen_tide_mask/`: generated instance masks.
- `vis_tide_concat/`: output visualizations.
- `_plans/sampling_plan.json`: selected prompts and output identifiers.

For all 2,909 records, set `JSONL_PATH=../examples/prompts.jsonl` and
`MAX_PROMPTS=0`, and choose a separate `OUTPUT_DIR`.

## ControlNet demo

```bash
cd controlnet
conda activate controlnet
export META_DIR=../examples/demo.jsonl
TRAIN_META_DIR="$META_DIR" OUTPUT_DIR=./outputs/demo/flowmap \
NUMS=4 NUM_GPUS=1 bash pipeline/2_generate_flowmap.sh

conda activate cellpose-dino
INPUT_DIR=./outputs/demo/flowmap OUTPUT_DIR=./outputs/demo/json \
NUM_GPUS=1 bash pipeline/3_flowmap_to_json_distributed.sh

conda activate controlnet
INPUT_DIR=./outputs/demo/flowmap OUTPUT_DIR=./outputs/demo/controlnet \
NUMS=4 NUM_GPUS=1 bash pipeline/4_json_to_img_contolnet_0.sh
```

The first stage generates flowmaps from text. The second stage segments them
into instance JSONs. The third stage generates microscopy images using those
JSONs and prompts.

Expected outputs under `controlnet/outputs/demo/`:

- `flowmap/`: four generated flowmaps, with neighboring JSONs after step 2.
- `json/all_json/` and `json/vis/`: annotation copies and segmentation overlays.
- `controlnet/controlnet-latest/`: condition/generated-image comparison PNGs.
- `controlnet/controlnet-latest-metadata.jsonl`: generated image metadata.

For all 2,909 records, set `META_DIR=../examples/prompts.jsonl` and
`TRAIN_META_DIR="$META_DIR"`, with separate output directories. `NUMS` is a
target image count, not an input-row limit; use `demo.jsonl` for a small run.
Use empty output directories when checking expected counts.

## Cellpose-DINO demo

Ten example input images are bundled in [segmentation/images/](segmentation/images/).
See the [segmentation demo](segmentation/README.md) for the complete command,
expected instance-mask outputs, and runtime.
These images are inputs for the standalone segmentation demo; TIDE and
ControlNet continue to use the JSONL files above.

## Validation and timing

The source hash, input fields, and selected records have been checked. Both
models read the same identifiers and text from this input set. ControlNet's
final stage chooses prompts within each category, so a shared input file alone
does not guarantee one-to-one prompt/output correspondence for comparisons.

The TIDE and ControlNet generation demos have not yet been run with model
weights on these packaged inputs; their inference times remain to be recorded.
The ten-image Cellpose-DINO demo has been tested on one RTX 4090 D (24 GB):
1.35 minutes including startup and model loading, excluding installation
and weight downloads. See [segmentation runtime](segmentation/README.md#runtime).
The approximately 30-minute installation estimate is separate from demo runtime.
