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
#SBATCH -J CellResDM_Evaluation
#! Which project should be charged (NB Wilkes2 projects end in '-GPU'):
#SBATCH -A MPHIL-DIS-SL2-GPU
#! How many whole nodes should be allocated?
#SBATCH --nodes=1
#! How many (MPI) tasks will there be in total?
#! Note probably this should not exceed the total number of GPUs in use.
#SBATCH --ntasks=1
#! Specify the number of GPUs per node (between 1 and 4; must be 4 if nodes>1).
#! Note that the job submission script will enforce no more than 32 cpus per GPU.
#SBATCH --gres=gpu:1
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
echo -e "\nRunning CellResDM_evaluation scripts.py\n"
# Environmental variables for the training script:
export PYTHONWARNINGS="ignore::FutureWarning"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

#############################################
# On Validation set - CellResDM, for testing
#############################################
# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-13/04-24-57/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-19/15-16-14/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-20/12-09-59/checkpoint_90000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-24/15-33-57/checkpoint_40000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.cellSAM_feature_conditioning=True \
#     model.cellSAM_adapter.out_channels=5 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-27/15-58-09/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     dataset.bf_channels=3 \
#     model.unet_params.in_channels=15 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDM \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=2025-06-28/13-28-17/checkpoint_50000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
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
    eval.max_num_samples=16000 \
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
#     eval.ckpt_tag=2025-06-20/12-06-36/checkpoint_100000 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.dit_cellres.depth=28 \
#     model.dit_cellres.hidden_size=1152 \
#     model.dit_cellres.patch_size=8 \
#     model.dit_cellres.num_heads=16 \

# python -m src.evaluate \
#     --config-name main.yaml \
#     model.type=CellResDiT \
#     eval.stage=test \
#     eval.num_vis=5 \
#     eval.ckpt_tag=repa_layer16/checkpoint_60000_16 \
#     eval.use_ema=True \
#     eval.pure_vis_num_cellprofiler=500 \
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
#     model.dit_cellres.depth=28 \
#     model.dit_cellres.hidden_size=1152 \
#     model.dit_cellres.patch_size=8 \
#     model.dit_cellres.num_heads=16 \
#     model.dit_cellres.repa_cellsam=True \
#     model.dit_cellres.repa_alignment_layer=16 \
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
#     eval.max_num_samples=16000 \
#     data_loader.val.batch_size=1 \
#     data_loader.test.batch_size=16 \
 
# ConvUNet ckpt path:
# /home/xw453/data/hpc-work/thesis/xw453/checkpoints_hydra/2025-06-14/00-16-19/checkpoint_50000.pth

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