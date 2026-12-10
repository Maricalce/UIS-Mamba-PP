"""UIS-Mamba++-S configuration for UIIS (36 epochs, effective BS=4)."""
import os

_base_ = ['../vssm1/mask_rcnn_vssm_fpn_coco_small_ms_3x.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/UIIS/UDW')
pretrained_path = os.environ.get('UIS_MAMBA_PP_PRETRAINED') or None

model = dict(
    backbone=dict(
        pretrained=pretrained_path,
        drop_path_rate=0.35,
        use_dynamic_tree=True,
        use_hsw=True,
        use_8conn=True,
        ema_inheritance=True,
        offset_step_scale=1.0,
        hsm_num_groups=16,
        differentiable_descriptors=True,
        mask_padding=True,
        loss_mod_weight=0.1,
    ),
)

img_norm_cfg = dict(
    mean=[81.236, 113.761, 117.095],
    std=[60.598, 58.471, 62.821],
    to_rgb=True,
)
_ms_scales = [(1333, h) for h in range(800, 479, -32)]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='AutoAugment',
        policies=[
            [
                dict(type='Resize', img_scale=_ms_scales, multiscale_mode='value', keep_ratio=True),
            ],
            [
                dict(type='Resize', img_scale=[(1333, 400), (1333, 500), (1333, 600)],
                     multiscale_mode='value', keep_ratio=True),
                dict(type='RandomCrop', crop_type='absolute_range',
                     crop_size=(384, 600), allow_negative_crop=False),
                dict(type='Resize', img_scale=_ms_scales, multiscale_mode='value',
                     override=True, keep_ratio=True),
            ],
        ]),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_masks']),
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        ann_file=os.path.join(data_root, 'annotations/train.json'),
        img_prefix=os.path.join(data_root, 'train/'),
        pipeline=train_pipeline,
    ),
    val=dict(
        ann_file=os.path.join(data_root, 'annotations/val.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
    test=dict(
        ann_file=os.path.join(data_root, 'annotations/val.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
)

optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=0.00012,
    betas=(0.9, 0.999),
    weight_decay=0.08,
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys={
            'patch_embed': dict(lr_mult=0.55),
            'levels.0.': dict(lr_mult=0.55),
            'levels.1.': dict(lr_mult=0.68),
            'levels.2.': dict(lr_mult=0.82),
            'levels.3.': dict(lr_mult=0.95),
            'TreeSSM.A_logs': dict(decay_mult=0.0),
            'TreeSSM.Ds': dict(decay_mult=0.0),
            'dt_projs_bias': dict(decay_mult=0.0),
            'deform_module': dict(lr_mult=1.5, decay_mult=0.0),
            'pruning_module': dict(lr_mult=2.2, decay_mult=0.0),
            'hsw_module': dict(lr_mult=2.2, decay_mult=0.0),
        },
    ),
)

optimizer_config = dict(
    _delete_=True,
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=35, norm_type=2),
)

lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    by_epoch=False,
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=0.001,
    min_lr_ratio=0.01,
)

workflow = [('train', 1)]
custom_hooks = [
    dict(type='NumClassCheckHook'),
    dict(type='UISMechanismHook', interval=100, stage=3, priority='BELOW_NORMAL'),
    dict(
        type='ExpMomentumEMAHook',
        momentum=0.001,
        total_iter=3000,
        interval=2,
        skip_buffers=True,
        priority=49,
    ),
]
work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_small_uiis')
