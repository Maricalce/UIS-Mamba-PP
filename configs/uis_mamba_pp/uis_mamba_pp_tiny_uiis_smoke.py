"""Two-image 1-epoch smoke-test config for verifying installation and CUDA kernels."""
import os

_base_ = ['./uis_mamba_pp_tiny_uiis.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/UIIS/UDW')

data = dict(
    samples_per_gpu=2,
    train=dict(
        ann_file=os.path.join(data_root, 'annotations/train_smoke.json'),
        img_prefix=os.path.join(data_root, 'train/'),
    ),
    val=dict(
        ann_file=os.path.join(data_root, 'annotations/val_smoke.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
    test=dict(
        ann_file=os.path.join(data_root, 'annotations/val_smoke.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
)

runner = dict(type='EpochBasedRunner', max_epochs=1)
log_config = dict(interval=1, hooks=[dict(type='TextLoggerHook')])
work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_tiny_uiis_smoke')
