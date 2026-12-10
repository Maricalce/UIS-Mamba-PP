"""UIS-Mamba++-T configuration for USIS10K multi-class (36 epochs, BS=4)."""
import os

_base_ = ['./uis_mamba_pp_tiny_uiis.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/USIS10K')

USIS10K_CLASSES = (
    'wrecks/ruins', 'fish', 'reefs', 'aquatic plants',
    'human divers', 'robots', 'sea-floor',
)

data = dict(
    samples_per_gpu=4,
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

work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_tiny_usis10k')
