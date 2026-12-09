_base_ = ['../_our_/water_r50_fpn_ms3x.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='MM_GrootV',
        out_indices=(0, 1, 2, 3),
        pretrained=None,
        channels=80,
        depths=[2, 2, 9, 2],
        mlp_ratio=4.0,
        drop_rate=0.0,
        drop_path_rate=0.2,
        act_layer='GELU',
        norm_layer='LN',
        post_norm=False,
        with_cp=False,
        ssm_ratio=2.0,
        ssm_rank_ratio=2,
        d_conv=3,
        conv_bias=False,
        dt_rank='auto',
    ),
    neck=dict(in_channels=[80, 160, 320, 640]),
    roi_head=dict(mask_head=dict(num_heads_in_gat=2)),
)
