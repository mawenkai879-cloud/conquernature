# CONQUER (Full Model)

This repository contains the full CONQUER image-text retrieval model: **CLIP backbone + Token Selection + Rematch loss** (the `wo/ccl` configuration from the ablation study below, which achieved the best overall retrieval performance without the CCL loss term).

## Model configuration

| Component | Enabled | Weight/Arg |
|---|---|---|
| Rematch loss | √ | `rematch_weight=0.5` |
| Token Selection | √ | `select_ratio=0.3` |
| CCL loss | × | `ccl_weight=0.0` |

Launch script: `scripts/run_model.sh`

```bash
pip install -r requirements.txt
bash scripts/run_model.sh 1k   # or: bash scripts/run_model.sh 5k
```

Before running, edit `root_dir` in `scripts/run_model.sh` to point to your local COCO images directory, and adjust `CUDA_VISIBLE_DEVICES` / `--nproc_per_node` to match your available GPUs.

## Project layout

- `model/` – CLIP backbone, token selection, rematch/CCL loss modules
- `processor/` – training/eval loop
- `solver/` – optimizer & LR scheduler
- `datasets/` – dataset loaders (COCO, Flickr30K, CUHK-PEDES, ICFG-PEDES, RSTPReid)
- `utils/` – logging, checkpointing, metrics, tokenizer
- `train.py` / `test.py` – entry points
- `scripts/run_model.sh` – launch script for this configuration

## Ablation results (COCO)

Four configurations were compared by toggling Rematch and Token Selection with CCL always off:

| Config | Rematch | Token Selection |
|---|---|---|
| baseline | × | × |
| token only | × | √ |
| rematch only | √ | × |
| **wo/ccl (this repo)** | √ | √ |

### COCO 1K

| Config | t2i R1 | t2i R5 | t2i R10 | i2t R1 | i2t R5 | i2t R10 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 74.22 | 93.21 | 96.27 | 87.08 | 98.03 | 99.01 |
| token only | 76.13 | 93.49 | 96.51 | 88.66 | 98.72 | 99.41 |
| rematch only | 75.09 | 93.1 | 96.15 | 88.86 | 98.92 | 99.41 |
| **wo/ccl** | **76.82** | **93.93** | **96.65** | **88.95** | 98.42 | 99.31 |

### COCO 5K

| Config | t2i R1 | t2i R5 | t2i R10 | i2t R1 | i2t R5 | i2t R10 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 51.59 | 78.76 | 87 | 66.82 | 88.76 | 94.5 |
| token only | 52.02 | 79.08 | 87.29 | 67.02 | 89.08 | 94.38 |
| rematch only | 51.68 | 78.77 | 86.85 | 67.04 | 88.96 | 94.6 |
| **wo/ccl** | **52.08** | **79.14** | 87.5 | **67.3** | **89.18** | **94.76** |

## Notes

- Trained checkpoints are not included in this repository (large binary files, see `.gitignore`). Re-run `scripts/run_model.sh` to reproduce the model, or contact the repo owner for the trained weights.
- Pretrained CLIP weights and datasets must be prepared separately and referenced via the script arguments.
