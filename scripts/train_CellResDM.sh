#! /bin/bash

export PYTHONWARNINGS="ignore::FutureWarning"
# export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" # For saving memory
###############################
# Train with single GPU
###############################
export CUDA_VISIBLE_DEVICES=0,1
# python -m src.main \

# -------------------------
# Way to rusume training with checkpoint with optimizer state
# -------------------------
# checkpointing.resume=your_ckpt_path \
# checkpointing.resume_optimizer=True \



###################################################################
# Run the training script with multiple GPUs distributed training
###################################################################

# -----------------------------------
# Training CellResDiT with REPA alignment loss
# -----------------------------------
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
         -m src.main \
         --config-name main.yaml \
         ddp.launcher=pytorch          \
         data_loader.train.batch_size=2  \
         training.vis_training_interval=2000 \
         checkpointing.ckpt_save_interval=10000 \
         model.type=CellResDiT \
         training.num_steps=100001 \
         model.dit_cellres.depth=28 \
         model.dit_cellres.hidden_size=1152 \
         model.dit_cellres.patch_size=8 \
         model.dit_cellres.num_heads=16 \
         model.dit_cellres.repa_cellsam=True \
         model.dit_cellres.repa_alignment_layer=8 \
         training.dit_cellres.cellSAM_repa_loss_weight=1.0 \
         training.dit_cellres.repa_loss_mode="dot" \
         wandb.name="CellResDM-512x512-DiT-XL8-REPA-Layer8-dot-${now:%Y%m%d_%H-%M-%S}" \
         wandb.mode=disabled \


# -----------------------------------
# Training CellResDiT
# -----------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          model.type=CellResDiT \
#          training.num_steps=100001 \
#          model.dit_cellres.depth=28 \
#          model.dit_cellres.hidden_size=1152 \
#          model.dit_cellres.patch_size=8 \
#          model.dit_cellres.num_heads=16 \
#          wandb.name="CellResDM-512x512-DiT-XL8-${now:%Y%m%d_%H-%M-%S}" \
#          wandb.mode=disabled \


# ----------------------------------
# Training CellResDM with resume ckpt
# ----------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-13/04-24-57/latest_checkpoint.pth \
#          checkpointing.resume_optimizer=False \
#          optimizer.lr=5e-6 \
#          training.num_steps=90001 \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \


# ---------------------------------
# Training CellResDM with CellSAM feature conditioning
# ---------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          checkpointing.ckpt_save_interval=10000 \
#          model.cellSAM_feature_conditioning=True \

# ---------------------------------
# Training CellResDM with CellSAM feature conditioning and alignment loss
# ---------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          model.cellSAM_feature_conditioning=True \
#          model.cellSAM_adapter.out_channels=5 \
#          model.cellSAM_feature_alignment_loss_weight=1.0 \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-CellSAM-32-feat-align-loss" \
#          wandb.mode=disabled \


# ---------------------------------
# Training CellResDM with bf_imgs 3 channels
# ---------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=100 \
#          checkpointing.ckpt_save_interval=10000 \
#          dataset.bf_channels=3 \
#          model.unet_params.in_channels=15 \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-3ChannelBF" \

# ---------------------------------
# Training CellResDM with cross-attention conditioning (w/ wo CellSAM feature conditioning)
# ---------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          optimizer.lr=5e-6 \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          training.val_interval=100 \
#          model.cellSAM_feature_conditioning=True \
#          model.unet_params.conditioning_type="crossattn" \
#          wandb.mode=disabled \

# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          model.unet_params.conditioning_type="crossattn" \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-CrossAttn-Conditioning" \
#          wandb.mode=disabled \
