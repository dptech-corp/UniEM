# uni-em

<p align="center">
  <img src="assets/teaser.png" height="120" alt="Uni-AIMS logo"/>
</p>

Synthetic data generation and segmentation for microscopy / electron-microscopy
(SEM) images. The repository contains two complementary generative pipelines
that synthesize paired "image + annotation" training data, and one instance
segmentation model that both produces conditioning annotations for the
pipelines and closes the quality-evaluation loop.

<p align="center">
  <img src="assets/1.png" width="90%" alt="SEM instance segmentation results"/>
</p>

<p align="center">
  <img src="assets/2.jpg" width="80%" alt="Supported EM analysis tasks: particle, pore, crack, whisker, agglomerate, crystal orientation, fiber diameter"/>
</p>

## Components

| Component | What it does | Documentation |
| --- | --- | --- |
| [Z-Image-tide](Z-Image-tide) | **TIDE** three-branch joint generation on Z-Image-base: one forward pass from a text prompt yields **image + depth/flowmap + instance mask** together | [Z-Image-tide/README.md](Z-Image-tide/README.md) |
| [controlnet](controlnet) | SDXL ControlNet pipeline: text → flowmap → instance-segmentation JSON → structurally aligned SEM image | [controlnet/README.md](controlnet/README.md) |
| [cellpose-dino](cellpose-dino) | DINOv3 + Cellpose-SAM instance segmentation; produces the conditioning JSONs and serves as the segmentation backend for quality evaluation (AP / IoU / Dice) | [cellpose-dino/README.md](cellpose-dino/README.md) |

How they fit together:

```
                 ┌─────────────────────────────── feedback: which synthetic data helps ──────────────────────────────┐
                 ▼                                                                                                  │
real SEM data ──► train generative model ──► sample (image + annotation) ──► cellpose-dino segmentation ──► evaluate ┘
                 (Z-Image-tide / controlnet)                                      (AP / IoU / Dice / gFID / CLIPScore)
```

## Weights (HuggingFace)

| Repository | Contents |
| --- | --- |
| [homura12138/zimage-tide-sem](https://huggingface.co/homura12138/zimage-tide-sem) | TIDE checkpoint (4-part layout) + stage-1 T2I LoRA + stage-2 mini-transformer |
| [homura12138/sdxl-controlnet-sem](https://huggingface.co/homura12138/sdxl-controlnet-sem) | ControlNet checkpoint + SDXL image LoRA + flowmap LoRA |
| [homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem) | cellpose-dino vitl/1024 SEM checkpoint + config |

Public base models (Z-Image-base, SDXL, VAE, DINOv3, CLIP) are downloaded
directly from HuggingFace; see each component's README for links.

## Dataset

[homura12138/uni-em-aigc-sem](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem) —
the merged synthetic SEM image/annotation dataset produced by these pipelines.

## Quick start

Each component is self-contained with its own environment, weights section and
inference demo — start from its README:

- Text-prompt → image + depth + mask in one pass: [Z-Image-tide/README.md](Z-Image-tide/README.md)
- Three-step controllable pipeline (flowmap → JSON → image): [controlnet/README.md](controlnet/README.md)
- Instance segmentation on SEM images: [cellpose-dino/README.md](cellpose-dino/README.md)

## License

See [LICENSE](LICENSE). Components built on third-party code (Z-Image,
diffusers ControlNet example, cellpose) also follow their respective licenses.
