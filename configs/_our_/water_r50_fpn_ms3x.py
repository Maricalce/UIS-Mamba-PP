_base_ = ['./water_r50_fpn_1x.py']

img_norm_cfg = dict(
    mean=[81.236, 113.761, 117.095],
    std=[60.598, 58.471, 62.821],
    to_rgb=True,
)
_ms_scales = [(1333, h) for h in range(800, 479, -32)]
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', img_scale=_ms_scales, multiscale_mode='value', keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_masks']),
]

data = dict(train=dict(pipeline=train_pipeline))
evaluation = dict(metric=['bbox', 'segm'], classwise=True, interval=1)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[27, 33],
)
runner = dict(type='EpochBasedRunner', max_epochs=36)
