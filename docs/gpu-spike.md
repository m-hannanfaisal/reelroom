# GPU spike notes (Part 1)

Kaggle GPU used:

| Model | Task | Resolution / length | VRAM | Seconds per output | License | Commercial use? | Result |
|---|---|---|---|---|---|---|---|
| FLUX.1 schnell | image | | | | | | |
| SDXL-Turbo (fallback) | image | 512x896, fp16, 2 steps | 8.6 GB | 6.7 | Stability Community License | yes under $1M revenue, register with Stability AI | used for Full mode images |
| LTX-Video (`Lightricks/LTX-Video`) | image to video | 480x704, 49 frames, 30 steps, bf16, model CPU offload | 10.6 GB | 317 | depends on version: 0.9 RAIL-M; newer Open Weights (paid above $10M revenue); version not checked yet | yes under $10M revenue | stable but nearly static: motion prompts matter |
| Stable Video Diffusion | image to video | | | | | | |

## Decision

Clip model, or motion effects only: LTX-Video clips for up to 3 scenes, motion effects for the rest. Numbers are the project owner's own measurements on Kaggle.
