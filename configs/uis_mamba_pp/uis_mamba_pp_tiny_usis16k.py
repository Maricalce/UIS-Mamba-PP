"""UIS-Mamba++-T configuration for USIS16K (158 classes, 36 epochs, BS=4)."""
import os

_base_ = ['./uis_mamba_pp_tiny_uiis.py']

repo_root = os.path.abspath(os.environ.get('UIS_MAMBA_PP_ROOT', os.getcwd()))
data_root = os.path.join(repo_root, 'data/USIS16K')

USIS16K_CLASSES = ('Diver', 'Swimmer', 'Geoduck', 'LinckiaLaevigata', 'MantaRay', 'ElectricRay', 'Sawfish', 'BullheadShark', 'GreatWhiteShark', 'WhaleShark', 'HammerheadShark', 'ThresherShark', 'SeaDragon', 'Hippocampus', 'MorayEel', 'ObicularBatfish', 'Lionfish', 'Trumpetfish', 'Flounder', 'Frogfish', 'Sailfish', 'EnoplosusArmatus', 'PseudanthiasPleurotaenia', 'Mola', 'MoorishIdol', 'BicolorAngelfish', 'AtlanticSpadefish', 'SpottedDrum', 'ThreespotAngelfish', 'ChromisDimidiata', 'RedseaBannerfish', 'HeniochusVarius', 'MaldivesDamselfish', 'ScissortailSergeant', 'FireGoby ', 'Twin-spotGoby', 'Porcupinefish', 'YellowBoxfish', 'BlackspottedPuffer', 'BlueParrotfish', 'StoplightParrotfish', 'PomacentrusSulfureus', 'LunarFusilier', 'OcellarisClownfish', 'CinnamonClownfish', 'RedSeaClownfish', 'PinkAnemonefish', 'OrangeSkunkClownfish', 'GiantWrasse', 'SpottedWrasse', 'AnampsesTwistii', 'Blue-spottedWrasse', 'SlingjawWrasse', 'Red-breastedWrasse', 'PeacockGrouper', 'PotatoGrouper', 'Graysby', 'RedmouthGrouper', 'HumpbackGrouper', 'CoralHind', 'Porkfish', 'AnyperodonLeucogrammicus', 'WhitespottedSurgeonfish', 'Orange-bandSurgeonfish', 'ConvictSurgeonfish', 'SohalSurgeonfish', 'RegalBlueTang', 'LinedSurgeonfish', 'AchillesTang', 'PowderBlueTang', 'WhitecheekSurgeonfish', 'SaddleButterflyfish', 'MirrorButterflyfish', 'BluecheekButterflyfish', 'BlacktailButterflyfish', 'RaccoonButterflyfish', 'ThreadfinButterflyfish', 'EritreanButterflyfish', 'PyramidButterflyfish', 'CopperbandButterflyfish', 'GiantClams', 'Scallop', 'Abalone', 'QueenConch', 'Nautilus', 'TritonSTrumpet', 'SeaSlug', 'DumboOctopus', 'Blue-ringedOctopus', 'CommonOctopus', 'Squid', 'Cuttlefish', 'SeaAnemone', 'LionSManeJellyfish', 'MoonJellyfish', 'FriedEggJellyfish', 'FanCoral', 'ElkhornCoral', 'BrainCoral', 'SeaUrchin', 'SeaCucumber', 'Crinoid', 'OreasterReticulatus', 'ProtoreasterNodosus', 'KillerWhale', 'SpermWhale', 'HumpbackWhale', 'Seal', 'Manatee', 'SeaLion', 'Dolphin', 'Walrus', 'Dugong', 'Turtle', 'Snake', 'Homarus', 'SpinyLobster', 'CommonPrawn', 'MantisShrimp', 'KingCrab', 'HermitCrab', 'CancerPagurus', 'SwimmingCrab', 'SpannerCrab', 'Penguin', 'Sponge', 'PlasticBag', 'PlasticBottle', 'PlasticCup', 'PlasticBox', 'GlassBottle', 'SurgicalMask', 'Tyre', 'Can', 'Shipwreck', 'WreckedAircraft', 'WreckedCar', 'WreckedTank', 'Gun', 'Phone', 'Ring', 'Boots', 'Glasses', 'Coin', 'Statue', 'Amphora', 'Anchor', 'ShipSWheel', 'AUV', 'ROV', 'MilitarySubmarines', 'PersonalSubmarines', 'ShipSAnode', 'OverBoardValve', 'Propeller', 'SeaChestGrating', 'SubmarinePipeline', 'PipelineSAnode')

model = dict(
    backbone=dict(num_classes=158),
    roi_head=dict(
        bbox_head=dict(num_classes=158),
        mask_head=dict(classes_num_in_stages=[158, 158, 1]),
    ),
)

data = dict(
    samples_per_gpu=4,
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

evaluation = dict(metric=['bbox', 'segm'], classwise=False, interval=1)
work_dir = os.path.join(repo_root, 'work_dirs/uis_mamba_pp_tiny_usis16k')
