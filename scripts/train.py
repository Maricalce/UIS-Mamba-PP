#!/usr/bin/env python3
"""Single-GPU training entry point for UIS-Mamba++."""

import argparse
import os
import os.path as osp
import sys
import time

import torch
from mmcv import Config, DictAction, mkdir_or_exist

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from mmdet.apis import set_random_seed, train_detector
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmdet.utils import (collect_env, get_device, get_root_logger,
                         replace_cfg_vals, setup_multi_processes)


def patch_mmcv_torch_scatter_compat():
    """Adapt MMCV 1.7 CUDA scatter stream lookup to PyTorch 2.x."""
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
    parser.add_argument('--work-dir', help='directory for logs and checkpoints')
    parser.add_argument('--resume-from', help='checkpoint to resume training from')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    patch_mmcv_torch_scatter_compat()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            'Expose exactly one CUDA device via CUDA_VISIBLE_DEVICES before training'
        )

    os.environ.setdefault('UIS_MAMBA_PP_ROOT', REPO_ROOT)
    cfg = replace_cfg_vals(Config.fromfile(args.config))
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if args.no_validate:
        cfg.workflow = [('train', 1)]
    setup_multi_processes(cfg)
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.work_dir = args.work_dir or cfg.get('work_dir') or osp.join(
        './work_dirs', osp.splitext(osp.basename(args.config))[0]
    )
    if args.resume_from:
        cfg.resume_from = args.resume_from
    cfg.gpu_ids = [0]
    cfg.device = get_device()
    cfg.seed = args.seed
    mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)
    env_info = '\n'.join(f'{k}: {v}' for k, v in collect_env().items())
    logger.info('Environment info:\n' + '-' * 60 + '\n' + env_info)
    logger.info(f'Visible GPU: {torch.cuda.get_device_name(0)}')

    set_random_seed(args.seed, deterministic=args.deterministic)
    model = build_detector(
        cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg')
    )
    model.init_weights()

    datasets = [build_dataset(cfg.data.train)]
    meta = dict(seed=args.seed, exp_name=osp.basename(args.config), config=cfg.pretty_text)
    train_detector(
        model,
        datasets,
        cfg,
        distributed=False,
        validate=not args.no_validate,
        timestamp=timestamp,
        meta=meta,
    )


if __name__ == '__main__':
    main()
