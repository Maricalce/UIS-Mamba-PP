#!/usr/bin/env python3
"""Single-GPU evaluation entry point for UIS-Mamba++."""

import argparse
import os
import os.path as osp
import sys

import torch
from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from mmdet.apis import single_gpu_test
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector
from mmdet.utils import replace_cfg_vals


def patch_mmcv_torch_scatter_compat():
    from mmcv.parallel import _functions

    original_get_stream = _functions._get_stream

    def get_stream(device):
        if isinstance(device, int):
            device = torch.device('cuda', device)
        return original_get_stream(device)

    _functions._get_stream = get_stream


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='path to the MMDetection config')
    parser.add_argument('checkpoint', help='path to trained checkpoint (.pth)')
    parser.add_argument('--eval', nargs='+', default=['bbox', 'segm'], help='evaluation metrics')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    patch_mmcv_torch_scatter_compat()
    os.environ.setdefault('UIS_MAMBA_PP_ROOT', REPO_ROOT)

    cfg = replace_cfg_vals(Config.fromfile(args.config))
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.model.pretrained = None
    cfg.model.backbone.pretrained = None
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)

    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(), device_ids=[0])

    outputs = single_gpu_test(model, data_loader, show=False)
    eval_kwargs = dict(metric=args.eval, classwise=True)
    results = dataset.evaluate(outputs, **eval_kwargs)
    for k, v in results.items():
        print(f'{k}: {v}')


if __name__ == '__main__':
    main()
