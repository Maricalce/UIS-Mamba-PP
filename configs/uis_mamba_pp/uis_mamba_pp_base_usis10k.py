"""UIS-Mamba++-B configuration for USIS10K multi-class (36 epochs, effective BS=4)."""
import os

_base_ = ['./uis_mamba_pp_base_uiis.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/USIS10K')

USIS10K_CLASSES = (
    'wrecks/ruins', 'fish', 'reefs', 'aquatic plants',
    'human divers', 'robots', 'sea-floor',
)

model = dict(
    backbone=dict(
        drop_path_rate=0.45,
        offset_step_scale=1.0,
    ),
)

optimizer = dict(
    weight_decay=0.08,
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        classes=USIS10K_CLASSES,
        ann_file=os.path.join(data_root, 'multi_class_annotations/multi_class_train_annotations.json'),
        img_prefix=os.path.join(data_root, 'train/'),
    ),
    val=dict(
        classes=USIS10K_CLASSES,
        ann_file=os.path.join(data_root, 'multi_class_annotations/multi_class_val_annotations.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
    test=dict(
        classes=USIS10K_CLASSES,
        ann_file=os.path.join(data_root, 'multi_class_annotations/multi_class_test_annotations.json'),
        img_prefix=os.path.join(data_root, 'test/'),
    ),
)

custom_hooks = [
    dict(type='NumClassCheckHook'),
    dict(type='UISMechanismHook', interval=100, stage=3, priority='BELOW_NORMAL'),
    dict(
        type='ExpMomentumEMAHook',
        momentum=0.0006,
        total_iter=5000,
        interval=2,
        skip_buffers=True,
        priority=49,
    ),
]
work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_base_usis10k')
