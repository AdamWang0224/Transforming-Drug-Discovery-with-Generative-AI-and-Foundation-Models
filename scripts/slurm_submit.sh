#!/bin/bash
#!
#! Example SLURM job script for Wilkes3 (AMD EPYC 7763, ConnectX-6, A100)
#! Last updated: Fri 30 Jul 11:07:58 BST 2021
#!

#!#############################################################
#!#### Modify the options in this section as appropriate ######
#!#############################################################

#! sbatch directives begin here ###############################
#! Name of the job:
#SBATCH -J CellResDM_Training
#! Which project should be charged (NB Wilkes2 projects end in '-GPU'):
#SBATCH -A MPHIL-DIS-SL2-GPU
#! How many whole nodes should be allocated?
#SBATCH --nodes=1
#! How many (MPI) tasks will there be in total?
#! Note probably this should not exceed the total number of GPUs in use.
#SBATCH --ntasks=1
#! Specify the number of GPUs per node (between 1 and 4; must be 4 if nodes>1).
#! Note that the job submission script will enforce no more than 32 cpus per GPU.
#SBATCH --gres=gpu:2
#! How much wallclock time will be required?
#SBATCH --time=36:00:00
#! What types of email messages do you wish to receive?
#SBATCH --mail-type=ALL
#! Uncomment this to prevent the job from being requeued (e.g. if
#! interrupted by node failure or system downtime):
##SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err


#! Do not change:
#SBATCH -p ampere

#! sbatch directives end here (put any additional directives above this line)

#! Notes:
#! Charging is determined by GPU number*walltime. 

#! Number of nodes and tasks per node allocated by SLURM (do not change):
numnodes=$SLURM_JOB_NUM_NODES
numtasks=$SLURM_NTASKS
mpi_tasks_per_node=$(echo "$SLURM_TASKS_PER_NODE" | sed -e  's/^\([0-9][0-9]*\).*$/\1/')
#! ############################################################
#! Modify the settings below to specify the application's environment, location 
#! and launch method:

#! Modules to load (uncomment the relevant lines):
cd /home/xw453/data/hpc-work/thesis/xw453
source CellResDM/bin/activate
echo "✅ Activated CellResDM and entered thesis directory"
echo "SLURM job id: $SLURM_JOB_ID  |  Node list: $SLURM_JOB_NODELIST"
echo "Start time  : $(date)"

echo -e "\nStarting pipeline steps:\n==========================="
echo -e "\nRunning CellResDM_training scripts.py\n"
# Environmental variables for the training script:
export PYTHONWARNINGS="ignore::FutureWarning"

###############################
# Train with single GPU
###############################
# export CUDA_VISIBLE_DEVICES=0,1
# python -m src.main \
# checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-09/16-28-53/checkpoint_100.pth \
# checkpointing.resume_optimizer=True \


# ###################################################################
# # Run the training script with multiple GPUs distributed training
# ###################################################################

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
#          model.cellSAM_feature_alignment_loss_weight=2.0 \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-CellSAM-5-feat-align-loss-2.0-Resume1" \
#          checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-24/16-19-34/latest_checkpoint.pth \
#          checkpointing.resume_optimizer=True \

# ---------------------------------
# Training CellResDM with cross-attention conditioning
# ---------------------------------
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
         -m src.main \
         --config-name main.yaml \
         ddp.launcher=pytorch          \
         data_loader.train.batch_size=2  \
         training.vis_training_interval=2000 \
         checkpointing.ckpt_save_interval=10000 \
         model.unet_params.conditioning_type="crossattn" \
         wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-CrossAttn-Conditioning" \
         checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-29/17-05-28/latest_checkpoint.pth \
         checkpointing.resume_optimizer=True \

# -------------------------------------
# Training 3 channels bf_imgs CellResDM
# -------------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          dataset.bf_channels=3 \
#          model.unet_params.in_channels=15 \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-3ChannelBF" \
         

# ---------------------------------
# Train raw CellResDM with basic settings
# ---------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \

# --------------------------------
# Training CellResDM using derived time MSE loss
# --------------------------------
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.use_time_mse_weight=True \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \

# --------------------------------
# For training CellResDM for a maximum of 60000 + 90001 steps
# --------------------------------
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


################################################################################
# Run the training script with multiple GPUs distributed training UNet_baseline
################################################################################
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main_unet_baseline \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          model.type=DeepHCS \

################################################################################
# Run the training script with multiple GPUs distributed training pix2pix
################################################################################
# torchrun --standalone --nproc_per_node=2 --master_port=9989 \
#          -m src.main_p2p_gan_baseline \
#          --config-name main.yaml \
#          ddp.launcher=pytorch          \
#          data_loader.train.batch_size=2  \
#          training.vis_training_interval=2000 \
#          checkpointing.ckpt_save_interval=10000 \
#          model.type=Pix2Pix \
#          wandb.name="CellResDM-pix2pix-${now:%Y%m%d_%H-%M-%S}" \

################################################################################
# Run the training script with multiple GPUs distributed training CellResDiT
################################################################################
# --------------------------------
# CellResDiT XL4/8 original settings
# --------------------------------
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
#          model.dit_cellres.patch_size=4 \
#          model.dit_cellres.num_heads=16 \
#          wandb.name="CellResDM-512x512-${now:%Y%m%d_%H-%M-%S}-DiT-XL4-Resume2" \
#          checkpointing.resume=/home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-24/12-19-18/latest_checkpoint.pth \
#          checkpointing.resume_optimizer=True \

# --------------------------------
# CellResDiT XL8 with REPA alignment loss
# --------------------------------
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
#          model.dit_cellres.repa_cellsam=True \
#          model.dit_cellres.repa_alignment_layer=8 \
#          training.dit_cellres.cellSAM_repa_loss_weight=1.0 \
#          training.dit_cellres.repa_loss_mode="dot" \
#          wandb.name="CellResDM-512x512-DiT-XL8-REPA-Layer8-dot-${now:%Y%m%d_%H-%M-%S}" \


echo -e "\nFinished running CellResDM_training scripts.py\n"
echo "End time    : $(date)"
#! Insert additional module load commands after this line if needed:

#! Full path to application executable: 
# application=""

#! Run options for the application:
# options=""

#! Work directory (i.e. where the job will run):
workdir="$SLURM_SUBMIT_DIR"  # The value of SLURM_SUBMIT_DIR sets workdir to the directory
                             # in which sbatch is run.

#! Are you using OpenMP (NB this is unrelated to OpenMPI)? If so increase this
#! safe value to no more than 128:
export OMP_NUM_THREADS=1

#! Number of MPI tasks to be started by the application per node and in total (do not change):
np=$[${numnodes}*${mpi_tasks_per_node}]

#! Choose this for a pure shared-memory OpenMP parallel program on a single node:
#! (OMP_NUM_THREADS threads will be created):
# CMD="$application $options"

#! Choose this for a MPI code using OpenMPI:
#CMD="mpirun -npernode $mpi_tasks_per_node -np $np $application $options"


###############################################################
### You should not have to change anything below this line ####
###############################################################

cd $workdir
echo -e "Changed directory to `pwd`.\n"

JOBID=$SLURM_JOB_ID

echo -e "JobID: $JOBID\n======" 
echo "Time: `date`"
echo "Running on master node: `hostname`"
echo "Current directory: `pwd`"

if [ "$SLURM_JOB_NODELIST" ]; then
        #! Create a machine file:
        export NODEFILE=`generate_pbs_nodefile`
        cat $NODEFILE | uniq > machine.file.$JOBID
        echo -e "\nNodes allocated:\n================"
        echo `cat machine.file.$JOBID | sed -e 's/\..*$//g'`
fi

echo -e "\nnumtasks=$numtasks, numnodes=$numnodes, mpi_tasks_per_node=$mpi_tasks_per_node (OMP_NUM_THREADS=$OMP_NUM_THREADS)"

echo -e "\nExecuting command:\n==================\n$CMD\n"

eval $CMD