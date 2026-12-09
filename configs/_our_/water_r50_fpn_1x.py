_base_ = [
    '../_base_/models/mask_rcnn_r50_fpn.py',
    '../_base_/datasets/coco_instance.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py',
]

model = dict(
    roi_head=dict(
        type='WaterRoIHead',
        mask_head=dict(
            _delete_=True,
            type='WaterMaskHead',
            num_convs_gff=2,
            num_convs_lcf=2,
            image_patch_token=3,
            graph_top_k=11,
            num_heads_in_gat=2,
            classes_num_in_stages=[7, 7, 1],
            stage_output_mask_size=[14, 28, 56],
            loss_cfg=dict(
                type='LaplacianCrossEntropyLoss',
                stage_lcf_loss_weight=[0.25, 0.65, 1.0],
                boundary_width=3,
                start_stage=2),
        ),
    ),
)

data = dict(samples_per_gpu=4, workers_per_gpu=0)
optimizer_config = dict(_delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
evaluation = dict(metric=['bbox', 'segm'], classwise=True, interval=1)
checkpoint_config = dict(interval=1)
