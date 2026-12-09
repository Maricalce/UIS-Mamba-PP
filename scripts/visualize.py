#!/usr/bin/env python3
"""Render 5-panel IGS (deformed MST) and Unsupervised HSM (regions + gate) visualizations."""

import argparse
import os
import os.path as osp
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from mmcv import Config

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from mmdet.apis import inference_detector, init_detector

UIIS_CLASSES = (
    'fish', 'reefs', 'aquatic plants', 'wrecks/ruins',
    'human divers', 'robots', 'sea-floor',
)


def visualize_image(model, img_path: Path, out_path: Path, stage=3, block_idx=-1, score_thr=0.35):
    target_scan = model.backbone.levels[stage - 1].blocks[block_idx].TreeSSM
    target_scan.debug_capture = True
    try:
        result = inference_detector(model, str(img_path))
    finally:
        target_scan.debug_capture = False

    dbg = {k: v for k, v in target_scan.last_scan_debug.items()}
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    vis_pred_bgr = model.show_result(
        img_bgr, result, score_thr=score_thr, font_size=11, thickness=2, show=False)
    plt.close('all')
    vis_pred_rgb = cv2.cvtColor(vis_pred_bgr, cv2.COLOR_BGR2RGB)

    ih, iw = img_rgb.shape[:2]
    H, W = dbg['feature_hw']
    edge_gate = dbg.get('edge_gate')
    coords = dbg.get('deformed_coords')
    parent_edges = dbg.get('parent_edges', dbg.get('tree_edges'))
    tree_costs = dbg.get('tree_edge_weights')

    valid_h, valid_w = H, W
    if edge_gate is not None and parent_edges is not None and parent_edges.numel() > 0:
        valid_e = edge_gate[0].numpy() > 1e-3
        if valid_e.any() and not valid_e.all():
            v_nodes = np.unique(parent_edges[0].numpy()[valid_e].reshape(-1))
            valid_h = int((v_nodes // W).max()) + 1
            valid_w = int((v_nodes % W).max()) + 1

    fig, axes = plt.subplots(1, 5, figsize=(24, 4.4), dpi=200)

    axes[0].imshow(img_rgb)
    axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(img_rgb, alpha=0.50)
    if coords is not None and parent_edges is not None and parent_edges.numel() > 0:
        xy = coords[0].numpy()
        gx = (xy[:, 0] + 1.0) * 0.5 * max(W - 1, 1)
        gy = (xy[:, 1] + 1.0) * 0.5 * max(H - 1, 1)
        px = gx / max(valid_w - 1, 1) * (iw - 1)
        py = gy / max(valid_h - 1, 1) * (ih - 1)
        edges = parent_edges[0].numpy()
        keep = ((edges[:, 0] // W < valid_h) & (edges[:, 0] % W < valid_w) &
                (edges[:, 1] // W < valid_h) & (edges[:, 1] % W < valid_w))
        if edge_gate is not None:
            keep = keep & (edge_gate[0].numpy() > 1e-3)
        edges_v = edges[keep]
        segs = np.stack([
            np.stack([px[edges_v[:, 0]], py[edges_v[:, 0]]], axis=-1),
            np.stack([px[edges_v[:, 1]], py[edges_v[:, 1]]], axis=-1),
        ], axis=1)
        if tree_costs is not None and keep.any():
            c_valid = tree_costs[0].numpy()[keep]
            lo, hi = float(np.percentile(c_valid, 5)), float(np.percentile(c_valid, 95))
            if hi <= lo + 1e-6:
                hi = lo + 1e-3
            lc = LineCollection(segs, array=c_valid, cmap='coolwarm', clim=(lo, hi), linewidths=1.0, alpha=0.90)
            axes[1].add_collection(lc)
            plt.colorbar(lc, ax=axes[1], fraction=0.042, pad=0.02)
        else:
            axes[1].add_collection(LineCollection(segs, colors='cyan', linewidths=0.8, alpha=0.8))
    axes[1].set_xlim(0, iw - 1)
    axes[1].set_ylim(ih - 1, 0)
    axes[1].set_title(f'Stage {stage} IGS Deformed MST', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    labels = dbg.get('node_labels')
    if labels is not None:
        lab_map = labels[0].reshape(H, W).numpy()[:valid_h, :valid_w]
        lut = np.array([[43, 131, 186], [215, 25, 28], [26, 150, 65]], dtype=np.uint8)
        rgb_lab = cv2.resize(lut[lab_map], (iw, ih), interpolation=cv2.INTER_NEAREST)
        axes[2].imshow((0.42 * img_rgb + 0.58 * rgb_lab).astype(np.uint8))
    else:
        axes[2].imshow(img_rgb)
    axes[2].set_title('HSM Regions (BG / BD / IN)', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    phi_out = dbg.get('phi_out')
    if phi_out is not None:
        hm = phi_out[0].mean(dim=-1).reshape(H, W).numpy()[:valid_h, :valid_w]
    else:
        hm = np.ones((valid_h, valid_w), dtype=np.float32)
    hm_up = cv2.resize(hm, (iw, ih), interpolation=cv2.INTER_LINEAR)
    vmin, vmax = float(np.percentile(hm_up, 2)), float(np.percentile(hm_up, 98))
    if vmax <= vmin + 1e-6:
        vmax = vmin + 1e-3
    im4 = axes[3].imshow(hm_up, cmap='coolwarm', vmin=vmin, vmax=vmax)
    plt.colorbar(im4, ax=axes[3], fraction=0.042, pad=0.02)
    axes[3].set_title('HSM Gate $\\phi_{out}$', fontsize=12, fontweight='bold')
    axes[3].axis('off')

    axes[4].imshow(vis_pred_rgb)
    axes[4].set_title(f'Predicted Masks (thr={score_thr})', fontsize=12, fontweight='bold')
    axes[4].axis('off')

    fig.subplots_adjust(left=0.01, right=0.98, top=0.90, bottom=0.03, wspace=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=str)
    parser.add_argument('checkpoint', type=str)
    parser.add_argument('--img-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--num-images', type=int, default=8)
    parser.add_argument('--stage', type=int, default=3)
    parser.add_argument('--score-thr', type=float, default=0.35)
    args = parser.parse_args()

    os.environ.setdefault('UIS_MAMBA_PP_ROOT', REPO_ROOT)
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device='cuda:0')
    model.CLASSES = UIIS_CLASSES

    imgs = sorted(p for p in args.img_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))[:args.num_images]
    for p in imgs:
        visualize_image(model, p, args.out_dir / f'{p.stem}_vis.png', stage=args.stage, score_thr=args.score_thr)
    print(f'Saved {len(imgs)} visualizations to {args.out_dir}')


if __name__ == '__main__':
    main()
