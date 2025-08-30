#! /bin/bash

export PYTHONWARNINGS="ignore::FutureWarning"

################################################################################
# Run the training script with multiple GPUs distributed training UNet_baseline
################################################################################
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
         -m src.main_unet_baseline \
         --config-name main.yaml \
         ddp.launcher=pytorch          \
         data_loader.train.batch_size=2  \
         model.type=DeepHCS \
        #  checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-16/23-49-22/latest_checkpoint.pth \
        #  checkpointing.resume_optimizer=True \