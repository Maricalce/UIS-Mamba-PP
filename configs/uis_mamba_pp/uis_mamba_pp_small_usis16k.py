"""UIS-Mamba++-S configuration for USIS16K (158 classes, 36 epochs, effective BS=4)."""
import os

_base_ = ['./uis_mamba_pp_small_uiis.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/USIS16K')

USIS16K_CLASSES = ('Diver', 'Swimmer', 'Geoduck', 'LinckiaLaevigata', 'MantaRay', 'ElectricRay', 'Sawfish', 'BullheadShark', 'GreatWhiteShark', 'WhaleShark', 'HammerheadShark', 'ThresherShark', 'SeaDragon', 'Hippocampus', 'MorayEel', 'ObicularBatfish', 'Lionfish', 'Trumpetfish', 'Flounder', 'Frogfish', 'Sailfish', 'EnoplosusArmatus', 'PseudanthiasPleurotaenia', 'Mola', 'MoorishIdol', 'BicolorAngelfish', 'AtlanticSpadefish', 'SpottedDrum', 'ThreespotAngelfish', 'ChromisDimidiata', 'RedseaBannerfish', 'HeniochusVarius', 'MaldivesDamselfish', 'ScissortailSergeant', 'FireGoby ', 'Twin-spotGoby', 'Porcupinefish', 'YellowBoxfish', 'BlackspottedPuffer', 'BlueParrotfish', 'StoplightParrotfish', 'PomacentrusSulfureus', 'LunarFusilier', 'OcellarisClownfish', 'CinnamonClownfish', 'RedSeaClownfish', 'PinkAnemonefish', 'OrangeSkunkClownfish', 'GiantWrasse', 'SpottedWrasse', 'AnampsesTwistii', 'Blue-spottedWrasse', 'SlingjawWrasse', 'Red-breastedWrasse', 'PeacockGrouper', 'PotatoGrouper', 'Graysby', 'RedmouthGrouper', 'HumpbackGrouper', 'CoralHind', 'Porkfish', 'AnyperodonLeucogrammicus', 'WhitespottedSurgeonfish', 'Orange-bandSurgeonfish', 'ConvictSurgeonfish', 'SohalSurgeonfish', 'RegalBlueTang', 'LinedSurgeonfish', 'AchillesTang', 'PowderBlueTang', 'WhitecheekSurgeonfish', 'SaddleButterflyfish', 'MirrorButterflyfish', 'BluecheekButterflyfish', 'BlacktailButterflyfish', 'RaccoonButterflyfish', 'ThreadfinButterflyfish', 'EritreanButterflyfish', 'PyramidButterflyfish', 'CopperbandButterflyfish', 'GiantClams', 'Scallop', 'Abalone', 'QueenConch', 'Nautilus', 'TritonSTrumpet', 'SeaSlug', 'DumboOctopus', 'Blue-ringedOctopus', 'CommonOctopus', 'Squid', 'Cuttlefish', 'SeaAnemone', 'LionSManeJellyfish', 'MoonJellyfish', 'FriedEggJellyfish', 'FanCoral', 'ElkhornCoral', 'BrainCoral', 'SeaUrchin', 'SeaCucumber', 'Crinoid', 'OreasterReticulatus', 'ProtoreasterNodosus', 'KillerWhale', 'SpermWhale', 'HumpbackWhale', 'Seal', 'Manatee', 'SeaLion', 'Dolphin', 'Walrus', 'Dugong', 'Turtle', 'Snake', 'Homarus', 'SpinyLobster', 'CommonPrawn', 'MantisShrimp', 'KingCrab', 'HermitCrab', 'CancerPagurus', 'SwimmingCrab', 'SpannerCrab', 'Penguin', 'Sponge', 'PlasticBag', 'PlasticBottle', 'PlasticCup', 'PlasticBox', 'GlassBottle', 'SurgicalMask', 'Tyre', 'Can', 'Shipwreck', 'WreckedAircraft', 'WreckedCar', 'WreckedTank', 'Gun', 'Phone', 'Ring', 'Boots', 'Glasses', 'Coin', 'Statue', 'Amphora', 'Anchor', 'ShipSWheel', 'AUV', 'ROV', 'MilitarySubmarines', 'PersonalSubmarines', 'ShipSAnode', 'OverBoardValve', 'Propeller', 'SeaChestGrating', 'SubmarinePipeline', 'PipelineSAnode')

model = dict(
    backbone=dict(
        num_classes=158,
        drop_path_rate=0.25,
        offset_step_scale=1.0,
    ),
    roi_head=dict(
        bbox_head=dict(num_classes=158),
        mask_head=dict(classes_num_in_stages=[158, 158, 1]),
    ),
)

optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=0.00009,
    betas=(0.9, 0.999),
    weight_decay=0.05,
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys={
            'patch_embed': dict(lr_mult=0.50),
            'levels.0.': dict(lr_mult=0.50),
            'levels.1.': dict(lr_mult=0.65),
            'levels.2.': dict(lr_mult=0.80),
            'levels.3.': dict(lr_mult=0.90),
            'TreeSSM.A_logs': dict(decay_mult=0.0),
            'TreeSSM.Ds': dict(decay_mult=0.0),
            'dt_projs_bias': dict(decay_mult=0.0),
            'deform_module': dict(lr_mult=1.5, decay_mult=0.0),
            'pruning_module': dict(lr_mult=2.0, decay_mult=0.0),
            'hsw_module': dict(lr_mult=2.0, decay_mult=0.0),
        },
    ),
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        classes=USIS16K_CLASSES,
        ann_file=os.path.join(data_root, 'annotations/instances_train_coco158.json'),
        img_prefix=os.path.join(data_root, 'train/'),
    ),
    val=dict(
        classes=USIS16K_CLASSES,
        ann_file=os.path.join(data_root, 'annotations/instances_val_coco158.json'),
        img_prefix=os.path.join(data_root, 'val/'),
    ),
    test=dict(
        classes=USIS16K_CLASSES,
        ann_file=os.path.join(data_root, 'annotations/instances_test_coco158.json'),
        img_prefix=os.path.join(data_root, 'test/'),
    ),
)

custom_hooks = [
    dict(type='NumClassCheckHook'),
    dict(type='UISMechanismHook', interval=100, stage=3, priority='BELOW_NORMAL'),
]
evaluation = dict(metric=['bbox', 'segm'], classwise=False, interval=1)
work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_small_usis16k')
