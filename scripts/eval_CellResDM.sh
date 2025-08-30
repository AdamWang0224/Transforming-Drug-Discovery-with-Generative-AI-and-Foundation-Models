#! /bin/bash

export PYTHONWARNINGS="ignore::FutureWarning"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_VISIBLE_DEVICES=0
#############################################
# On Validation set - CellResDM, for testing
#############################################
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-26/22-00-23_cellSAM_feature_alignment_loss_weight_1.0/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=32 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.cellSAM_feature_conditioning=True \
#     model.cellSAM_adapter.out_channels=5 \


# CellResDM with CellSAM feature conditioning dim 32:
# model.cellSAM_feature_conditioning=True \
# model.cellSAM_adapter.out_channels=32 \


# CellResDM with CellSAM feature conditioning dim 5:
# model.cellSAM_feature_conditioning=True \
# model.cellSAM_adapter.out_channels=5 \


# CellResDM with CellSAM feature conditioning dim 5 and alignment loss 1.0:
# model.cellSAM_feature_conditioning=True \
# model.cellSAM_adapter.out_channels=5 \


# CellResDM with CellSAM feature conditioning dim 5 and alignment loss 2.0:
# model.cellSAM_feature_conditioning=True \
# model.cellSAM_adapter.out_channels=5 \


# 3 channels bf_imgs:
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-27/15-58-09/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=80 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     dataset.bf_channels=3 \
#     model.unet_params.in_channels=15 \


# Cross-Attention CellResDM (with CellSAM feature conditioning)
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-28/13-28-17/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=80 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.unet_params.conditioning_type="crossattn" \
#     model.cellSAM_feature_conditioning=True


python -m src.evaluate \
    --config-name main.yaml \
    model.type=CellResDM \
    eval.stage=test \
    eval.num_vis=5 \
    eval.ckpt_tag=2025-06-30/09-49-28/checkpoint_50000 \
    eval.use_ema=True \
    eval.pure_vis_num_cellprofiler=500 \
    eval.max_num_samples=80 \
    data_loader.val.batch_size=1 \
    data_loader.test.batch_size=16 \
    model.unet_params.conditioning_type="crossattn" \


#############################################
# On Validation set - CellResDiT, for testing
#############################################

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDiT \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-20/12-06-36/checkpoint_60000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=80 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.dit_cellres.depth=28 \
#     model.dit_cellres.hidden_size=1152 \
#     model.dit_cellres.patch_size=8 \
#     model.dit_cellres.num_heads=16 \


# ---------------------------------
# CellResDiT with CellSAM feature representation alignment
# ---------------------------------
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDiT \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=repa_layer8/checkpoint_60000_8 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=80 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.dit_cellres.depth=28 \
#     model.dit_cellres.hidden_size=1152 \
#     model.dit_cellres.patch_size=8 \
#     model.dit_cellres.num_heads=16 \
#     model.dit_cellres.repa_cellsam=True \
#     model.dit_cellres.repa_alignment_layer=8 \
#     training.dit_cellres.repa_loss_mode="dot" \
    


#############################################
# On Validation set - ConvUNet, for testing
#############################################
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=UNet_baseline \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-14/00-16-19/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=160 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \


#############################################
# On Validation set - DeepHCS, for testing
#############################################
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=DeepHCS \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-17/00-49-35/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \


#############################################
# On Validation set - Pix2Pix, for testing
#############################################
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=Pix2Pix \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-28/02-12-54/checkpoint_60000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \

