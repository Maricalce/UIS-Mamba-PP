# UIS-Mamba++

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20Checkpoints-yellow)](https://huggingface.co/Maricalce/UIS-Mamba-PP)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Official implementation of **UIS-Mamba++: Iterative Graph Scan and Hidden State Modulation for Robust Underwater Instance Segmentation**.

All 9 pretrained checkpoints across **UIIS**, **USIS10K**, and **USIS16K** (Tiny, Small, and Base backbones) are available on Hugging Face: https://huggingface.co/Maricalce/UIS-Mamba-PP.

![UIS-Mamba++ Framework](Framework.png)

## Overview

UIS-Mamba++ extends Tree-SSM / GrootV with two end-to-end differentiable modules tailored to underwater instance segmentation:

1. **Iterative Graph Scan (IGS)**:
   - Iteratively refines patch sampling coordinates and scales across blocks within the same stage using current-block deep features and weighted five-point deformable sampling.
   - Constructs an 8-connected deformed graph with centered spatial-semantic edge costs, smooth EMA edge-cost inheritance across consecutive blocks, padding-token isolation, and Minimum Spanning Tree (MST) pruning.
2. **Hidden State Modulation (HSM)**:
   - Routes each patch into background, instance boundary, or instance interior using a differentiable graph-conditioned soft router over normalized features and MST structural descriptors $[d_i, c_i, \sigma_i^2]$, with gradients flowing back to $\alpha$ and the EMA inheritance factor.
   - Applies pre-scan scalar modulation $\phi_{\text{in}}$ to state injection and post-normalization channel-group gating $\phi_{\text{out}}$ (16 groups) after `out_norm`, regularized by edge-aware bilateral topology smoothness $\mathcal{L}_{\text{mod}}$.

![Qualitative Visualization of IGS and HSM](IGS-HSM.png)
*Visualization of Iterative Graph Scan (IGS) spanning trees and Hidden State Modulation (HSM) responses across diverse underwater scenes.*

![Learned 8-Connected Deformable MST Topology (IGS-HSM)](assets/IGS-HSM_MST.jpg)
*Learned 8-connected deformable Minimum Spanning Tree (Stage 3, Block 9) on the same six underwater scenes: cool blue edges indicate low-cost coherent interior/background traversal, while warm red edges delineate high-cost instance boundaries.*

## Model Zoo

All pretrained weights are hosted at [Maricalce/UIS-Mamba-PP](https://huggingface.co/Maricalce/UIS-Mamba-PP). Reported metrics below follow the paper benchmarks on UIIS, USIS10K, and USIS16K.

| Dataset | Backbone | Params | mAP | AP50 | AP75 | AP_S | AP_M | AP_L | Config | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **UIIS** | UIS-Mamba++-T | 58M | **30.3** | 49.0 | 32.6 | 10.6 | 25.5 | 42.8 | [config](configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py) | [HF (220 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/uiis/uis_mamba_pp_tiny_uiis.pth) |
| **UIIS** | UIS-Mamba++-S | 78M | **31.5** | 49.8 | 34.4 | 10.9 | 26.2 | 43.2 | [config](configs/uis_mamba_pp/uis_mamba_pp_small_uiis.py) | [HF (316 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/uiis/uis_mamba_pp_small_uiis.pth) |
| **UIIS** | UIS-Mamba++-B | 117M | **32.2** | 50.3 | 35.4 | 11.1 | 26.8 | 46.5 | [config](configs/uis_mamba_pp/uis_mamba_pp_base_uiis.py) | [HF (491 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/uiis/uis_mamba_pp_base_uiis.pth) |
| **USIS10K** | UIS-Mamba++-T | 58M | **45.8** | 63.2 | 51.9 | 18.5 | 38.6 | 58.3 | [config](configs/uis_mamba_pp/uis_mamba_pp_tiny_usis10k.py) | [HF (220 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis10k/uis_mamba_pp_tiny_usis10k.pth) |
| **USIS10K** | UIS-Mamba++-S | 78M | **47.3** | 65.0 | 53.5 | 19.2 | 39.7 | 59.8 | [config](configs/uis_mamba_pp/uis_mamba_pp_small_usis10k.py) | [HF (316 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis10k/uis_mamba_pp_small_usis10k.pth) |
| **USIS10K** | UIS-Mamba++-B | 117M | **49.0** | 66.1 | 54.8 | 20.1 | 41.2 | 62.5 | [config](configs/uis_mamba_pp/uis_mamba_pp_base_usis10k.py) | [HF (491 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis10k/uis_mamba_pp_base_usis10k.pth) |
| **USIS16K** | UIS-Mamba++-T | 58M | **84.4** | 97.2 | 90.7 | 60.1 | 78.1 | 84.9 | [config](configs/uis_mamba_pp/uis_mamba_pp_tiny_usis16k.py) | [HF (223 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis16k/uis_mamba_pp_tiny_usis16k.pth) |
| **USIS16K** | UIS-Mamba++-S | 78M | **85.1** | 97.5 | 91.5 | 61.0 | 79.3 | 85.6 | [config](configs/uis_mamba_pp/uis_mamba_pp_small_usis16k.py) | [HF (320 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis16k/uis_mamba_pp_small_usis16k.pth) |
| **USIS16K** | UIS-Mamba++-B | 117M | **85.7** | 97.9 | 92.0 | 61.2 | 80.4 | 86.5 | [config](configs/uis_mamba_pp/uis_mamba_pp_base_usis16k.py) | [HF (495 MB)](https://huggingface.co/Maricalce/UIS-Mamba-PP/resolve/main/usis16k/uis_mamba_pp_base_usis16k.pth) |

Quick download via `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="Maricalce/UIS-Mamba-PP",
    filename="uiis/uis_mamba_pp_base_uiis.pth",
)
```

## Repository Structure

```text
.
├── configs/
│   ├── _base_/                     # Base dataset, model, schedule, and runtime configs
│   ├── _our_/                      # WaterMaskHead detector configs
│   ├── vssm1/                      # GrootV-{T,S,B} base backbone configs
│   └── uis_mamba_pp/
│       ├── uis_mamba_pp_{tiny,small,base}_uiis.py     # UIIS configs (7 classes)
│       ├── uis_mamba_pp_{tiny,small,base}_usis10k.py  # USIS10K multi-class configs (7 classes)
│       ├── uis_mamba_pp_{tiny,small,base}_usis16k.py  # USIS16K configs (158 classes)
│       ├── uis_mamba_pp_tiny_uiis_standard_ms.py      # Standard multi-scale config (StepLR)
│       └── uis_mamba_pp_tiny_uiis_smoke.py            # 2-image smoke-test config
├── mmdet/                          # MMDetection + WaterMaskHead + UIS-Mamba++ backbone
├── scripts/
│   ├── download_uiis.py            # Download and verify UIIS dataset
│   ├── prepare_uiis_smoke.py       # Create 2-image smoke-test annotations
│   ├── train.py                    # Single-GPU training entry point
│   ├── eval.py                     # Single-GPU evaluation entry point
│   ├── visualize.py                # 5-panel IGS + HSM spatial visualization
│   └── visualize_multilayer.py     # Full 4-stage & Stage-3 consecutive-block visualization
├── tests/
│   └── test_uis_mamba_pp.py        # CUDA unit tests for IGS & HSM
├── third-party/TreeScan/           # TreeScan CUDA extension source (MIT)
├── assets/                         # Qualitative comparison figures (PDF & preview)
├── Framework.png
├── IGS-HSM.png
├── LICENSE
├── THIRD_PARTY_NOTICES.md
└── requirements.txt
```

## Installation

Tested with Python 3.10, PyTorch 2.6.0 (CUDA 12.4), and MMCV 1.7.0.

```bash
# 1. Clone the repository
git clone https://github.com/Maricalce/UIS-Mamba-PP.git
cd UIS-Mamba-PP

# 2. Create environment and install dependencies
conda create -n uis-mamba-pp python=3.10 -y
conda activate uis-mamba-pp
pip install -r requirements.txt

# 3. Build the TreeScan CUDA extension
cd third-party/TreeScan
pip install -e . --no-build-isolation
cd ../..

# 4. Install this package in editable mode
pip install -e . --no-build-isolation
```

Verify the installation and CUDA kernels:

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_uis_mamba_pp.py
```

## Dataset Preparation

- **UIIS** ([WaterMask](https://github.com/LiamLian0727/WaterMask), 3,937 train / 691 val images, 7 categories):
  ```bash
  python scripts/download_uiis.py --source huggingface
  ```
- **USIS10K** ([USIS-SAM](https://github.com/LiamLian0727/USIS-SAM), 7,442 train / 1,594 val / 1,596 test images, 7 multi-class categories): place under `data/USIS10K/`.
- **USIS16K** ([USIS16K](https://github.com/LinHong-HIT/USIS16K), 11,242 train / 1,539 val / 3,370 test images, 158 categories): place COCO-format annotations under `data/USIS16K/annotations/instances_{train,val,test}_coco158.json`.

Expected data layout:

```text
data/
├── UIIS/UDW/
│   ├── annotations/{train.json,val.json}
│   ├── train/
│   └── val/
├── USIS10K/
│   ├── multi_class_annotations/multi_class_{train,val,test}_annotations.json
│   └── {train,val,test}/
└── USIS16K/
    ├── annotations/instances_{train,val,test}_coco158.json
    └── {train,val,test}/
```

For training from ImageNet-1K initialization, download the pretrained MambaTree/GrootV checkpoints (`grootv_cls_tiny.pth`, `grootv_cls_small.pth`, `grootv_cls_base.pth`) from the [official MambaTree release](https://github.com/EasonXiao-888/MambaTree) and place them under `pretrained/`.

## Training

### Quick Smoke Test (2 images, 1 epoch)

```bash
python scripts/prepare_uiis_smoke.py
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis_smoke.py \
  --work-dir work_dirs/smoke --no-validate
```

### Full Training (36 epochs)

```bash
# Example: UIS-Mamba++-T on UIIS (replace config & pretrained weight for S/B or USIS10K/USIS16K)
UIS_MAMBA_PP_PRETRAINED=pretrained/grootv_cls_tiny.pth \
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  --work-dir work_dirs/uis_mamba_pp_tiny_uiis
```

To resume from a saved checkpoint:

```bash
UIS_MAMBA_PP_PRETRAINED=pretrained/grootv_cls_tiny.pth \
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  --work-dir work_dirs/uis_mamba_pp_tiny_uiis \
  --resume-from work_dirs/uis_mamba_pp_tiny_uiis/latest.pth
```

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval.py \
  configs/uis_mamba_pp/uis_mamba_pp_base_uiis.py \
  /path/to/uis_mamba_pp_base_uiis.pth
```

## Visualization

![Qualitative Comparison with IGS-HSM MST](assets/Vis_with_IGSHSM_MST.jpg)
*Qualitative comparison across underwater scenes with the corresponding Iterative Graph Scan and Hidden State Modulation (IGS-HSM) Minimum Spanning Tree visualization ([High-resolution PDF](assets/Vis_with_IGSHSM_MST.pdf)).*

### 5-Panel IGS + HSM Visualization

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/visualize.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  /path/to/uis_mamba_pp_tiny_uiis.pth \
  --img-dir data/UIIS/UDW/val \
  --out-dir visualizations/single \
  --num-images 8
```

### Multi-Stage & Stage-3 Consecutive-Block Evolution

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/visualize_multilayer.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  /path/to/uis_mamba_pp_tiny_uiis.pth \
  --images data/UIIS/UDW/val/XXL_600.jpg \
  --out-dir visualizations/multilayer
```

## Citation

If you find this repository helpful, please cite:

```bibtex
@misc{yu2026uismambapp,
  title  = {UIS-Mamba++: Iterative Graph Scan and Hidden State Modulation for Robust Underwater Instance Segmentation},
  author = {Yu, Zongji and Fang, Hao and Chen, Zhiyang and Kwong, Sam and Cong, Runmin},
  year   = {2026}
}

@inproceedings{cong2025uismamba,
  title     = {UIS-Mamba: Exploring Mamba for Underwater Instance Segmentation via Dynamic Tree Scan and Hidden State Weaken},
  author    = {Cong, Runmin and Yu, Zongji and Fang, Hao and Sun, Haoyan and Kwong, Sam},
  booktitle = {Proceedings of the ACM International Conference on Multimedia},
  pages     = {343--352},
  year      = {2025}
}
```

## License and Acknowledgements

This project is released under the [Apache-2.0 License](LICENSE). Built upon [MMDetection](https://github.com/open-mmlab/mmdetection), [WaterMask](https://github.com/LiamLian0727/WaterMask), and [MambaTree/GrootV](https://github.com/EasonXiao-888/MambaTree). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party license notices.
