# UIS-Mamba++

Official implementation of **UIS-Mamba++: Iterative Graph Scan and Hidden State Modulation for Robust Underwater Instance Segmentation**.

> **Note:** This initial release provides the complete training, evaluation, and visualization codebase. Pretrained UIS-Mamba++ checkpoints will be released publicly in a subsequent update.

![UIS-Mamba++ Framework](Framework.png)

## Overview

UIS-Mamba++ extends Tree-SSM / GrootV with two fully unsupervised, end-to-end differentiable modules tailored to underwater instance segmentation:

1. **Iterative Graph Scan (IGS)**:
   - Iteratively refines patch sampling coordinates and scales across blocks within the same stage using current-block deep features and weighted five-point deformable sampling.
   - Constructs an 8-connected deformed graph with centered spatial-semantic edge costs, smooth EMA edge-cost inheritance across consecutive blocks, padding-token isolation, and Minimum Spanning Tree (MST) pruning.
2. **Unsupervised Hidden State Modulation (HSM)**:
   - Routes each patch into background, instance boundary, or instance interior using a differentiable graph-conditioned soft router over normalized features and MST structural descriptors $[d_i, c_i, \sigma_i^2]$, with gradients flowing back to $\alpha$ and the EMA inheritance factor.
   - Applies pre-scan scalar modulation $\phi_{\text{in}}$ to state injection and post-normalization channel-group gating $\phi_{\text{out}}$ (16 groups) after `out_norm`, regularized by edge-aware bilateral topology smoothness $\mathcal{L}_{\text{mod}}$.

![Qualitative Visualization of IGS and HSM](IGS-HSM.png)
*Visualization of Iterative Graph Scan (IGS) spanning trees and Hidden State Modulation (HSM) responses across diverse underwater scenes.*

![Learned 8-Connected Deformable MST Topology (IGS-HSM)](assets/IGS-HSM_MST.jpg)
*Learned 8-connected deformable Minimum Spanning Tree (Stage 3, Block 9) on the same six underwater scenes: cool blue edges indicate low-cost coherent interior/background traversal, while warm red edges delineate high-cost instance boundaries.*

## Repository Structure

```text
.
├── configs/
│   ├── _base_/                     # Base dataset, model, schedule, and runtime configs
│   ├── _our_/                      # WaterMaskHead detector configs
│   ├── vssm1/                      # GrootV-T backbone config
│   └── uis_mamba_pp/
│       ├── uis_mamba_pp_tiny_uiis.py              # Flagship 100% unsupervised config (MS-Crop + CosineLR)
│       ├── uis_mamba_pp_tiny_uiis_standard_ms.py  # Standard multi-scale config (StepLR)
│       └── uis_mamba_pp_tiny_uiis_smoke.py        # 2-image smoke-test config
├── mmdet/                          # MMDetection + WaterMaskHead + UIS-Mamba++ backbone
├── scripts/
│   ├── download_uiis.py            # Download and verify UIIS dataset
│   ├── prepare_uiis_smoke.py       # Create 2-image smoke-test annotations
│   ├── train.py                    # Single-GPU training entry point
│   ├── eval.py                     # Single-GPU evaluation entry point
│   ├── visualize.py                # 5-panel IGS + HSM spatial visualization
│   └── visualize_multilayer.py     # Full 4-stage & Stage-3 9-block evolution visualization
├── tests/
│   └── test_uis_mamba_pp.py        # CUDA unit tests for IGS & Unsupervised HSM
├── third-party/TreeScan/           # TreeScan CUDA extension source (MIT)
├── assets/                       # Qualitative comparison figures (PDF & preview)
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

## Dataset Preparation (UIIS)

Download the official [UIIS dataset](https://github.com/LiamLian0727/WaterMask) (3,937 train / 691 val images, 7 categories) using either Google Drive (default) or Hugging Face:

```bash
python scripts/download_uiis.py --source huggingface
```

Expected layout:

```text
data/UIIS/UDW/
├── annotations/{train.json,val.json}
├── train/
└── val/
```

Download the ImageNet-1K pretrained MambaTree/GrootV-T checkpoint (`grootv_cls_tiny.pth`) from the [official MambaTree release](https://github.com/EasonXiao-888/MambaTree) and place it under `pretrained/grootv_cls_tiny.pth`.

## Training

### Quick Smoke Test (2 images, 1 epoch)

```bash
python scripts/prepare_uiis_smoke.py
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis_smoke.py \
  --work-dir work_dirs/smoke --no-validate
```

### Full UIIS Training (UIS-Mamba++-T, 36 epochs)

```bash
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
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  work_dirs/uis_mamba_pp_tiny_uiis/epoch_21.pth
```

## Visualization

![Qualitative Comparison with IGS-HSM MST](assets/Vis_with_IGSHSM_MST.jpg)
*Qualitative comparison across underwater scenes with the corresponding Iterative Graph Scan and Hidden State Modulation (IGS-HSM) Minimum Spanning Tree visualization ([High-resolution PDF](assets/Vis_with_IGSHSM_MST.pdf)).*

### 5-Panel IGS + HSM Visualization

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/visualize.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  work_dirs/uis_mamba_pp_tiny_uiis/latest.pth \
  --img-dir data/UIIS/UDW/val \
  --out-dir visualizations/single \
  --num-images 8
```

### Multi-Stage & Stage-3 Consecutive 9-Block Evolution

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/visualize_multilayer.py \
  configs/uis_mamba_pp/uis_mamba_pp_tiny_uiis.py \
  work_dirs/uis_mamba_pp_tiny_uiis/latest.pth \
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
