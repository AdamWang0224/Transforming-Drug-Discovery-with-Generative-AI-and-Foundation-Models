#! /bin/bash

export PYTHONWARNINGS="ignore::FutureWarning"

################################################################################
# Run the training script with multiple GPUs distributed training pix2pix
################################################################################
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
         -m src.main_p2p_gan_baseline \
         --config-name main.yaml \
         ddp.launcher=pytorch          \
         data_loader.train.batch_size=2  \
         model.type=Pix2Pix \
         training.val_interval=1000 \
         wandb.name="CellResDM-pix2pix-${now:%Y%m%d_%H-%M-%S}" \
        #  wandb.mode=disabled \
        #  checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-16/23-49-22/latest_checkpoint.pth \
        #  checkpointing.resume_optimizer=True \