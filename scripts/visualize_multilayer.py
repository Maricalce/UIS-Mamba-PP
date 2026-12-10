#!/usr/bin/env python3
"""Multi-stage and Stage 3 consecutive 9-block IGS + HSM evolution visualizer."""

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
from matplotlib.patches import Rectangle
import numpy as np
from mmcv import Config

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from mmdet.apis import inference_detector, init_detector

UIIS_CLASSES = (
    'fish', 'reefs', 'aquatic plants', 'wrecks/ruins',
    'human divers', 'robots', 'sea-floor',
)


def extract_all_layers(model, img_path: Path, score_thr=0.35):
    all_scans = []
    for s_idx, level in enumerate(model.backbone.levels):
        for b_idx, blk in enumerate(level.blocks):
            scan = blk.TreeSSM
            scan.debug_capture = True
            all_scans.append((s_idx + 1, b_idx + 1, scan))
    try:
        result = inference_detector(model, str(img_path))
    finally:
        for _, _, scan in all_scans:
            scan.debug_capture = False

    layers = {(s, b): {k: v for k, v in scan.last_scan_debug.items()} for s, b, scan in all_scans}
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    vis_pred_bgr = model.show_result(img_bgr, result, score_thr=score_thr, font_size=11, thickness=2, show=False)
    plt.close('all')
    vis_pred_rgb = cv2.cvtColor(vis_pred_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb, vis_pred_rgb, layers


def _valid_grid_and_edges(dbg, iw, ih):
    H, W = dbg['feature_hw']
    edge_gate = dbg.get('edge_gate')
    coords = dbg.get('deformed_coords')
    parent_edges = dbg.get('parent_edges', dbg.get('tree_edges'))
    tree_costs = dbg.get('tree_edge_weights')
    deform_params = dbg.get('deform_params')

    valid_h, valid_w = H, W
    if edge_gate is not None and parent_edges is not None and parent_edges.numel() > 0:
        valid_e = edge_gate[0].numpy() > 1e-3
        if valid_e.any() and not valid_e.all():
            v_nodes = np.unique(parent_edges[0].numpy()[valid_e].reshape(-1))
            valid_h = int((v_nodes // W).max()) + 1
            valid_w = int((v_nodes % W).max()) + 1

    px = py = None
    if coords is not None:
        xy = coords[0].numpy()
        gx = (xy[:, 0] + 1.0) * 0.5 * max(W - 1, 1)
        gy = (xy[:, 1] + 1.0) * 0.5 * max(H - 1, 1)
        px = gx / max(valid_w - 1, 1) * (iw - 1)
        py = gy / max(valid_h - 1, 1) * (ih - 1)

    edges_v = np.zeros((0, 2), dtype=np.int64)
    costs_v = np.zeros((0,), dtype=np.float32)
    if parent_edges is not None and parent_edges.numel() > 0:
        edges = parent_edges[0].numpy().astype(np.int64)
        keep = ((edges[:, 0] // W < valid_h) & (edges[:, 0] % W < valid_w) &
                (edges[:, 1] // W < valid_h) & (edges[:, 1] % W < valid_w))
        if edge_gate is not None:
            keep = keep & (edge_gate[0].numpy() > 1e-3)
        edges_v = edges[keep]
        if tree_costs is not None:
            costs_v = tree_costs[0].numpy()[keep]

    return H, W, valid_h, valid_w, px, py, edges_v, costs_v, deform_params


def _canonical_edge_set(edges_v):
    if len(edges_v) == 0:
        return set()
    a = np.minimum(edges_v[:, 0], edges_v[:, 1])
    b = np.maximum(edges_v[:, 0], edges_v[:, 1])
    return set(zip(a.tolist(), b.tolist()))


def _draw_mst_cost(ax, img_rgb, dbg, lw=0.8, show_cbar=False):
    ih, iw = img_rgb.shape[:2]
    _, _, _, _, px, py, edges_v, costs_v, _ = _valid_grid_and_edges(dbg, iw, ih)
    ax.imshow(img_rgb, alpha=0.48)
    if px is not None and len(edges_v) > 0:
        segs = np.stack([
            np.stack([px[edges_v[:, 0]], py[edges_v[:, 0]]], axis=-1),
            np.stack([px[edges_v[:, 1]], py[edges_v[:, 1]]], axis=-1),
        ], axis=1)
        if len(costs_v) == len(edges_v):
            lo, hi = float(np.percentile(costs_v, 5)), float(np.percentile(costs_v, 95))
            if hi <= lo + 1e-6:
                hi = lo + 1e-3
            lc = LineCollection(segs, array=costs_v, cmap='coolwarm', clim=(lo, hi), linewidths=lw, alpha=0.90)
            ax.add_collection(lc)
            if show_cbar:
                plt.colorbar(lc, ax=ax, fraction=0.042, pad=0.02).ax.tick_params(labelsize=7)
        else:
            ax.add_collection(LineCollection(segs, colors='#1f77b4', linewidths=lw, alpha=0.85))
    ax.set_xlim(0, iw - 1)
    ax.set_ylim(ih - 1, 0)
    ax.axis('off')


def _draw_mst_diff(ax, img_rgb, dbg, prev_dbg=None, lw_same=0.65, lw_new=1.15):
    ih, iw = img_rgb.shape[:2]
    _, _, _, _, px, py, edges_v, _, _ = _valid_grid_and_edges(dbg, iw, ih)
    ax.imshow(img_rgb, alpha=0.45)
    if prev_dbg is None or len(edges_v) == 0:
        _draw_mst_cost(ax, img_rgb, dbg, lw=lw_same + 0.1, show_cbar=False)
        return None
    _, _, _, _, _, _, prev_edges, _, _ = _valid_grid_and_edges(prev_dbg, iw, ih)
    prev_set = _canonical_edge_set(prev_edges)
    a = np.minimum(edges_v[:, 0], edges_v[:, 1])
    b = np.maximum(edges_v[:, 0], edges_v[:, 1])
    is_new = np.array([(int(u), int(v)) not in prev_set for u, v in zip(a, b)], dtype=bool)
    tur_pct = 100.0 * float(is_new.mean())
    if px is not None:
        for mask, col, lw, al in ((~is_new, '#2b6cb0', lw_same, 0.72), (is_new, '#e53e3e', lw_new, 0.95)):
            sel = edges_v[mask]
            if len(sel) > 0:
                segs = np.stack([
                    np.stack([px[sel[:, 0]], py[sel[:, 0]]], axis=-1),
                    np.stack([px[sel[:, 1]], py[sel[:, 1]]], axis=-1),
                ], axis=1)
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, alpha=al))
    ax.set_xlim(0, iw - 1)
    ax.set_ylim(ih - 1, 0)
    ax.axis('off')
    return tur_pct


def _draw_hsm_regions(ax, img_rgb, dbg):
    ih, iw = img_rgb.shape[:2]
    H, W, valid_h, valid_w, *_ = _valid_grid_and_edges(dbg, iw, ih)
    labels = dbg.get('node_labels')
    if labels is not None:
        lab_map = labels[0].reshape(H, W).numpy()[:valid_h, :valid_w]
        lut = np.array([[43, 131, 186], [215, 25, 28], [26, 150, 65]], dtype=np.uint8)
        rgb_lab = cv2.resize(lut[lab_map], (iw, ih), interpolation=cv2.INTER_NEAREST)
        ax.imshow((0.42 * img_rgb + 0.58 * rgb_lab).astype(np.uint8))
    else:
        ax.imshow(img_rgb)
    ax.axis('off')


def _draw_phi_heatmap(ax, img_rgb, dbg, show_cbar=False):
    ih, iw = img_rgb.shape[:2]
    H, W, valid_h, valid_w, *_ = _valid_grid_and_edges(dbg, iw, ih)
    phi_out = dbg.get('phi_out')
    hm = phi_out[0].mean(dim=-1).reshape(H, W).numpy()[:valid_h, :valid_w] if phi_out is not None else np.ones((valid_h, valid_w))
    hm_up = cv2.resize(hm, (iw, ih), interpolation=cv2.INTER_LINEAR)
    vmin, vmax = float(np.percentile(hm_up, 2)), float(np.percentile(hm_up, 98))
    if vmax <= vmin + 1e-6:
        vmax = vmin + 1e-3
    im = ax.imshow(hm_up, cmap='coolwarm', vmin=vmin, vmax=vmax)
    if show_cbar:
        plt.colorbar(im, ax=ax, fraction=0.042, pad=0.02).ax.tick_params(labelsize=7)
    ax.axis('off')


def _draw_igs_hsm_joint(ax, img_rgb, dbg):
    ih, iw = img_rgb.shape[:2]
    H, W, valid_h, valid_w, px, py, edges_v, _, deform_params = _valid_grid_and_edges(dbg, iw, ih)
    ax.imshow(img_rgb, alpha=0.62)
    if px is not None and len(edges_v) > 0:
        segs = np.stack([
            np.stack([px[edges_v[:, 0]], py[edges_v[:, 0]]], axis=-1),
            np.stack([px[edges_v[:, 1]], py[edges_v[:, 1]]], axis=-1),
        ], axis=1)
        ax.add_collection(LineCollection(segs, colors='#2563eb', linewidths=0.75, alpha=0.70))
    phi_out = dbg.get('phi_out')
    labels = dbg.get('node_labels')
    if px is not None and phi_out is not None:
        phi_1d = phi_out[0].mean(dim=-1).numpy()
        lab_1d = labels[0].numpy() if labels is not None else np.zeros(H * W, dtype=np.int64)
        scales = deform_params[0, :, 2:4].numpy() if deform_params is not None else np.ones((H * W, 2))
        cell_w, cell_h = iw / max(valid_w, 1), ih / max(valid_h, 1)
        ys, xs = np.meshgrid(np.arange(valid_h), np.arange(valid_w), indexing='ij')
        v_idx = (ys * W + xs).reshape(-1)
        phi_v = phi_1d[v_idx]
        p_lo, p_hi = float(np.percentile(phi_v, 10)), float(np.percentile(phi_v, 98))
        phi_norm = np.clip((phi_v - p_lo) / max(p_hi - p_lo, 1e-5), 0.0, 1.0)
        ax.scatter(px[v_idx], py[v_idx], s=3.0 + 26.0 * (phi_norm ** 1.6), c=phi_norm,
                   cmap='PuRd', vmin=0.05, vmax=1.0, alpha=0.82, edgecolors='none', zorder=3)
        fg_mask = (lab_1d[v_idx] > 0) & (phi_norm > 0.45)
        fg_nodes, fg_scores = v_idx[fg_mask], phi_norm[fg_mask]
        step = max(1, len(fg_nodes) // 140)
        for nid, sc in zip(fg_nodes[::step], fg_scores[::step]):
            bw, bh = cell_w * float(scales[nid, 0]) * 1.15, cell_h * float(scales[nid, 1]) * 1.15
            col = '#7e22ce' if lab_1d[nid] == 1 else '#c026d3'
            ax.add_patch(Rectangle((px[nid] - bw * 0.5, py[nid] - bh * 0.5), bw, bh,
                                   linewidth=0.75, edgecolor=col, facecolor='none',
                                   alpha=0.35 + 0.45 * sc, zorder=4))
    ax.set_xlim(0, iw - 1)
    ax.set_ylim(ih - 1, 0)
    ax.axis('off')


def render_stage3_chain(stem, img_rgb, layers, out_dir: Path):
    num_blocks = max(b for s, b in layers if s == 3)
    fig, axes = plt.subplots(3, num_blocks, figsize=(3.3 * num_blocks, 9.6), dpi=180)
    for b in range(1, num_blocks + 1):
        dbg = layers[(3, b)]
        prev = layers[(3, b - 1)] if b > 1 else None
        tur = _draw_mst_diff(axes[0, b - 1], img_rgb, dbg, prev_dbg=prev)
        axes[0, b - 1].set_title(f'S3-B1 (Init)' if b == 1 else f'S3-B{b} (TUR={tur:.1f}%)', fontsize=11, fontweight='bold')
        _draw_hsm_regions(axes[1, b - 1], img_rgb, dbg)
        _draw_phi_heatmap(axes[2, b - 1], img_rgb, dbg, show_cbar=(b == num_blocks))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.02, wspace=0.05, hspace=0.08)
    outp = out_dir / f'{stem}_stage3_chain.png'
    fig.savefig(outp, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def render_multiscale(stem, img_rgb, vis_pred_rgb, layers, out_dir: Path):
    s3_n = max(b for s, b in layers if s == 3)
    chosen = [
        (1, max(b for s, b in layers if s == 1), 'Stage 1 (H/4)'),
        (2, max(b for s, b in layers if s == 2), 'Stage 2 (H/8)'),
        (3, 1, 'Stage 3 B1'),
        (3, (s3_n + 1) // 2, f'Stage 3 B{(s3_n + 1) // 2}'),
        (3, s3_n, f'Stage 3 B{s3_n}'),
        (4, max(b for s, b in layers if s == 4), 'Stage 4 (H/32)'),
    ]
    fig, axes = plt.subplots(3, 7, figsize=(26, 10.0), dpi=190)
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Input Image', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].imshow(vis_pred_rgb)
    axes[1, 0].set_title('Predicted Masks', fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')
    _draw_igs_hsm_joint(axes[2, 0], img_rgb, layers[(3, s3_n)])
    axes[2, 0].set_title(f'IGS+HSM Joint (S3-B{s3_n})', fontsize=11, fontweight='bold')

    for idx, (s, b, ttl) in enumerate(chosen):
        col = idx + 1
        lw = 0.35 if s == 1 else (0.55 if s == 2 else (0.85 if s == 3 else 1.35))
        _draw_mst_cost(axes[0, col], img_rgb, layers[(s, b)], lw=lw, show_cbar=(col == 6))
        axes[0, col].set_title(ttl, fontsize=11, fontweight='bold')
        _draw_hsm_regions(axes[1, col], img_rgb, layers[(s, b)])
        _draw_phi_heatmap(axes[2, col], img_rgb, layers[(s, b)], show_cbar=(col == 6))

    fig.subplots_adjust(left=0.01, right=0.985, top=0.92, bottom=0.02, wspace=0.06, hspace=0.10)
    outp = out_dir / f'{stem}_all4stages.png'
    fig.savefig(outp, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=str)
    parser.add_argument('checkpoint', type=str)
    parser.add_argument('--images', nargs='+', required=True, help='Input image paths')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--score-thr', type=float, default=0.35)
    args = parser.parse_args()

    os.environ.setdefault('UIS_MAMBA_PP_ROOT', REPO_ROOT)
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device='cuda:0')
    model.CLASSES = tuple(cfg.data.test.get('classes', UIIS_CLASSES))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path_str in args.images:
        p = Path(path_str)
        img_rgb, vis_pred_rgb, layers = extract_all_layers(model, p, score_thr=args.score_thr)
        render_stage3_chain(p.stem, img_rgb, layers, args.out_dir)
        render_multiscale(p.stem, img_rgb, vis_pred_rgb, layers, args.out_dir)
    print(f'Saved multi-layer visualizations to {args.out_dir}')


if __name__ == '__main__':
    main()
