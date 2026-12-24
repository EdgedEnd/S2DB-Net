sampling_locations = 5
embed_dims = 128
bev_size = 256

model = dict(
    n_obj_classes=2,
    bev_size = bev_size,
    sate_size = 256,
    mem_feature_dim = 128,
    neck_output_dim = 256,
    branch_output_dim = 128,
    decoder_dim = 256,
    svi_backbone=dict(
        out_indices=(0, 1, 2, 3),
        pretrained="./checkpoints/vssmtiny_dp01_ckpt_epoch_292.pth",
        dims=96,
        depths=(2, 2, 9, 2),
        ssm_d_state=16,
        ssm_dt_rank="auto",
        ssm_ratio=2.0,
        mlp_ratio=0.0,
        downsample_version="v1",
        patchembed_version="v1"),

    svi_encoder_neck=dict(
        in_channels=[96, 192, 384, 768],
        out_channels=embed_dims
    ),
    
    svi_encoder_processer=dict(
                 bev_h=bev_size,
                 bev_w=bev_size,
                 embed_dims=embed_dims,
                 positional_encoding=dict(type='mmdet.SinePositionalEncoding',
                                          num_feats=embed_dims // 2,
                                          normalize=True),
                 mvt=dict(num_layers=4,
                         mvt_layers=dict(type='MVTLayer',
                                         sampling_cfgs=dict(
                                             type='Sampling',
                                             embed_dims=embed_dims,
                                             num_locations=sampling_locations),
                                         vssm_cfgs=dict(type='VSSM',
                                                        patch_size=sampling_locations,
                                                        in_chans=embed_dims,
                                                        depths=[2],
                                                        dims=embed_dims,
                                                        ssm_ratio=1.0,
                                                        mlp_ratio=0.0,
                                                        drop_path_rate=0.2,
                                                        norm_layer="ln")))),

    sate_backbone = dict(
            type='MSCAN_local',
            embed_dims=[64, 128, 320, 512],
            mlp_ratios=[8, 8, 4, 4],
            drop_rate=0.0,
            drop_path_rate=0.1,
            depths=[3, 3, 12, 3],
            norm_cfg=dict(
                type='SyncBN',
                requires_grad=True
            ),
            init_cfg=dict(
                type='Pretrained',
                checkpoint='./checkpoints/mscan_b.pth'
            )
    )
)

data = dict(
    train_split = 'train',
    val_split = 'val',
    sate_folder = 'images/sate_pavement',
    svi_folder = 'images/svi_pavement',
)

training_setting = dict(
    epochs = 40,
    batch_size = 4,
    world_size = 4,
    n_workers = 28,
    print_interval = 10,
    val_interval = 1,
    resume = None,
    load_model = None,
    optimizer = dict(
                    lr = 0.00005,
                    betas = (0.9, 0.999),
                    weight_decay = 0.01
    ),
    scheduler = dict(
                        lr_decay_rate= 0.7,
                        lr_epoch_per_decay=10
    )
)

