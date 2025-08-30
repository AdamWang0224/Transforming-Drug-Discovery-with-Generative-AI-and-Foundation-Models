from __future__ import annotations
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import warnings
from colorama import Fore
import lpips  # LPIPS loss for perceptual similarity
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import wandb
from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, \
                     nvmlDeviceGetMemoryInfo, nvmlDeviceGetUtilizationRates
import torch.distributed as dist

from src.dataset.dataset import CellPaintingDataset
from src.misc.vis_check import visualize_sample
from src.misc import os_and_save
from src.utils.dist_utils import get_dist_info, init_dist, setup_for_distributed
from src.utils.visualization_utils import visualize_multi_channel_sample, visualize_error_per_channel
from src.model.cellres_diffusion import CellResDM
from src.model.cellres_dit import CellResDiT
from src.model.ema_model import ModelEMA
from src.evaluate import validate_CellResDM, validate_CellResDM_bf_3channel

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
nvmlInit()
handle = nvmlDeviceGetHandleByIndex(0)

def log_full_gpu_stats(tag=""):
    mem = nvmlDeviceGetMemoryInfo(handle)
    util = nvmlDeviceGetUtilizationRates(handle)
    print(f"[{tag}] GPU memory used: {mem.used/1024**2:.1f}/{mem.total/1024**2:.1f} MB, "
          f"GPU util: {util.gpu}%  , Mem util: {util.memory}%")


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"

@hydra.main(config_path="../configs", 
            config_name="main", 
            version_base=None)

def train(cfg: DictConfig) -> None:
    # get local rank
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    cfg.ddp.local_rank = local_rank

    # --------------------------------
    # Print final configuration
    # --------------------------------
    if local_rank == 0:
        print("Effective training configuration:\n", cyan(OmegaConf.to_yaml(cfg)))
        print(f"Current working directory: {os.getcwd()}")

        os_and_save.save_args(cfg)
        os_and_save.check_path(cfg.training.checkpoint_dir)
        os_and_save.save_command(cfg.training.checkpoint_dir)

    # --------------------------------
    # set random seed
    # --------------------------------
    seed = cfg.training.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # If True, this will enable the cudnn auto-tuner to find the best algorithm to use for your hardware, but it may lead to non-deterministic results.
    torch.backends.cudnn.benchmark = True 

    # --------------------------------
    # Device
    # --------------------------------
    if cfg.training.device == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA requested but not available. Using CPU instead.")
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.training.device == "cuda" else "cpu")

    # --------------------------------
    # distributed training
    # --------------------------------
    if cfg.ddp.launcher == 'none':
        cfg.ddp.distributed = False # single gpu
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        cfg.ddp.distributed = True

        # # adjust batch size for each gpu
        # assert cfg.data_loader.train.batch_size % torch.cuda.device_count() == 0
        # cfg.data_loader.train.batch_size = cfg.data_loader.train.batch_size // torch.cuda.device_count()

        dist_params = dict(backend='nccl')
        init_dist(cfg.ddp.launcher, **dist_params)

        # re-set gpu_ids with distributed training mode
        _, world_size = get_dist_info()
        cfg.ddp.gpu_ids = list(range(world_size))
        device = torch.device('cuda:{}'.format(cfg.ddp.local_rank))


    # --------------------------------
    # model
    # --------------------------------
    if cfg.model.type.lower() == 'cellresdm':
        model = CellResDM(cfg).to(device)
    elif cfg.model.type.lower() == 'cellresdit':
        model = CellResDiT(cfg).to(device)
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}. Supported types: 'CellResDM'. This script is for training CellResDM only.")
    if local_rank == 0:
        print(model)
    scaler = GradScaler(enabled=cfg.training.use_amp)
    
    # multi-gpu
    if cfg.ddp.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model.to(device),
            device_ids=[cfg.ddp.local_rank],
            output_device=cfg.ddp.local_rank,
            )
        model_without_ddp = model.module
    else:
        if torch.cuda.device_count() > 1:
            print('Use %d GPUs' % torch.cuda.device_count())
            model = torch.nn.DataParallel(model)
            model_without_ddp = model.module
        else:
            model_without_ddp = model

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if local_rank == 0:
        print('Number of params:', num_params)
        save_name = '%d_parameters' % num_params
        open(os.path.join(cfg.training.checkpoint_dir, save_name), 'a').close()

    # --------------------------------
    # EMA model
    # --------------------------------
    ema = None
    if cfg.model.ema.enable:
        ema = ModelEMA(model_without_ddp, cfg, decay=cfg.model.ema.decay, device=cfg.model.ema.device)

    # --------------------------------
    # optimizer
    # --------------------------------
    if cfg.optimizer.type.lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )
    elif cfg.optimizer.type.lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )

    # Init wandb only on rank 0
    if local_rank == 0:
        wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=cfg.wandb.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
        )
        # watch model parameters and gradients
        wandb.watch(model_without_ddp, log="all", log_freq=cfg.training.log_interval)

    # --------------------------------
    # init steps and epochs 
    # --------------------------------
    start_epoch = 0
    start_step = 0

    # --------------------------------
    # resume training
    # --------------------------------
    if cfg.checkpointing.resume is not None:
        if local_rank == 0:
            print(f"Loading pretrained model from {cfg.checkpointing.resume}")
        
        # loc = 'cuda:{}'.format(cfg.ddp.local_rank) if torch.cuda.is_available() else 'cpu'
        loc = 'cpu'
        checkpoint = torch.load(cfg.checkpointing.resume, map_location=loc)

        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        model_without_ddp.to(device)

        # if resume optimizer, load optimizer and step
        if 'optimizer' in checkpoint and 'step' in checkpoint and 'epoch' in checkpoint and \
                cfg.checkpointing.resume_optimizer:
            print('Load optimizer')
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_step = checkpoint['step']
            start_epoch = checkpoint['epoch']
        
        if 'ema' in checkpoint and cfg.model.ema.enable:
            print('Load EMA model')
            ema.ema.load_state_dict(checkpoint['ema'])

        if 'scaler' in checkpoint and cfg.training.use_amp:
            print('Load scaler')
            scaler.load_state_dict(checkpoint['scaler'])

        if local_rank == 0:
            print(f"Start step: {start_step}, Start epoch: {start_epoch}")

    # --------------------------------
    # dataset
    # --------------------------------
    train_dataset = CellPaintingDataset(cfg.dataset, stage='train')

    # multi-processing
    if cfg.ddp.distributed:
        world_size = dist.get_world_size()  
        rank = dist.get_rank()              
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            # num_replicas=torch.cuda.device_count(),
            # rank=cfg.ddp.local_rank
            num_replicas=world_size,
            rank=rank,
            shuffle=cfg.data_loader.train.shuffle,
        )
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data_loader.train.batch_size,
        shuffle=False if train_sampler is not None else cfg.data_loader.train.shuffle,
        num_workers=cfg.data_loader.num_workers,
        pin_memory=cfg.data_loader.pin_memory if device.type == 'cuda' else False,
        sampler=train_sampler,
        drop_last=True
    )

    if cfg.data_loader.debug_data_loader and local_rank == 0:
        # This is to visualize some data samples for debugging
        for i, data_sample in enumerate(train_loader):
            if_imgs = data_sample['gt']
            bf_imgs = data_sample['bf']
            print(f"Batch {i}: IF images shape: {if_imgs.shape}, BF images shape: {bf_imgs.shape}")
            save_dir = "./code_test"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            for j in range(if_imgs.shape[0]):
                if_img = if_imgs[j].cpu().numpy()
                visualize_sample(if_img[0], save_dir, f"if_img_{i}_{j}.png")
            for j in range(bf_imgs.shape[0]):
                bf_img = bf_imgs[j].cpu().numpy()
                visualize_sample(bf_img[0], save_dir, f"bf_img_{i}_{j}.png")
            if i > 2:
                break

    last_epoch = start_step if cfg.checkpointing.resume and cfg.checkpointing.resume_optimizer else -1
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.optimizer.lr, cfg.training.num_steps + 10,
                                                       pct_start=0.05,
                                                       cycle_momentum=False,
                                                       anneal_strategy='cos',
                                                       last_epoch=last_epoch,
                                                       )
    if cfg.checkpointing.resume and cfg.checkpointing.resume_optimizer:
        assert 'scheduler' in checkpoint
        lr_scheduler.load_state_dict(checkpoint['scheduler'])

        # Set the last epoch to the one in the checkpoint
        # lr_scheduler.step(start_step)
        

    if local_rank == 0:
        summary_writer = SummaryWriter(cfg.training.checkpoint_dir)

    total_steps = start_step
    epoch = start_epoch
    print('Start training')

    if cfg.checkpointing.resume:
        del checkpoint
        torch.cuda.empty_cache()
    
    # --------------------------------
    # training steps
    # --------------------------------
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(device)

    while total_steps < cfg.training.num_steps:
        model.train()

        if cfg.ddp.distributed:
            train_sampler.set_epoch(epoch)

        log_full_gpu_stats(f"step {total_steps}")

        for i, sample in enumerate(train_loader):
            if_imgs = sample['gt'].to(device) # IF images, [B, C=5, H, W]
            bf_imgs = sample['bf'].to(device) # BF images, [B, C=5, H, W]


            if bf_imgs.dim() == 3:
                bf_imgs = bf_imgs.unsqueeze(0) # add batch dimension
                if_imgs = if_imgs.unsqueeze(0) 
            
            ######################################
            # Use 3-channel BF images
            ######################################
            # check if bf imgs has 3 channels, then it means we need to construct bf and if to 3*5 channels for residues
            if bf_imgs.shape[1] == 3:
                # Construct bf_imgs and if_imgs to 3*5 channels
                B, C_bf, H, W = bf_imgs.shape
                B2, C_if, H2, W2 = if_imgs.shape
                # We need to repeat every channel 3 times, likr [6,7,8] -> [6,6,6,6,6,...,8,8,8,8,8]
                bf15 = (
                    bf_imgs.unsqueeze(2)        # Add a new axis at position 2, shape (B, 3, 1, H, W)
                        .repeat(1, 1, 5, 1, 1)  # Repeat the 3 channels 5 times, shape (B, 3, 5, H, W)
                        .reshape(B, 15, H, W)   # Flatten the 3 and 5 channels into one dimension, shape (B, 15, H, W)
                )
                bf_imgs = bf15.contiguous()

                # for if, we just repeat the channels 5 times [1,2,3,4,5] -> [1,2,3,4,5,1,2,3,4,5,...]
                if15 = if_imgs.repeat(1, 3, 1, 1)  # (B, 5*3, H, W) = (B, 15, H, W)
                if_imgs = if15.contiguous()

            optimizer.zero_grad()

            # Loss calculation
            with autocast(enabled=cfg.training.use_amp):
                if cfg.training.use_time_mse_weight:
                    noise_pred, noisy_input, timestep, mse_time_weight_factor = model(bf_imgs=bf_imgs, if_imgs=if_imgs, 
                                                            return_noise_input=True,
                                                            return_time_dependent_mse_weight=True)
                    # MSE loss with time-dependent weight
                    mse_loss = F.mse_loss(noise_pred, if_imgs, reduction='none')
                    mse_loss = mse_loss * mse_time_weight_factor.unsqueeze(1).unsqueeze(2).unsqueeze(3)  # [B, C, H, W]
                    mse_loss = mse_loss.mean()

                else:
                    noise_pred, noisy_input, timestep = model(bf_imgs=bf_imgs, if_imgs=if_imgs, 
                                                            return_noise_input=True,
                                                            return_time_dependent_mse_weight=False)

                    # MSE loss
                    mse_loss = F.mse_loss(noise_pred, if_imgs)

                loss = cfg.training.mse_weight* mse_loss

                # LPIPS loss
                if cfg.training.lpips_weight > 0:
                    total_lpips_loss = 0.0
                    num_channels = noise_pred.shape[1] if noise_pred.dim() == 4 else noise_pred.shape[0]
                    for ch in range(num_channels):
                        # Note: LPIPS expects images in the range [0, 1] or [-1, 1]
                        x0_pred = noise_pred[:, ch:ch + 1, :, :].repeat(1, 3, 1, 1).clamp(-1.0, 1.0)
                        gt = if_imgs[:, ch:ch + 1, :, :].repeat(1, 3, 1, 1)

                        # Calculate LPIPS loss for the expanded image
                        channel_loss = lpips_loss_fn(x0_pred, gt)
                        total_lpips_loss += channel_loss

                    total_lpips_loss /= num_channels # average over channel
                    total_lpips_loss = total_lpips_loss.squeeze(0).squeeze(0).squeeze(0)
                    flag_nan = torch.any(torch.isnan(total_lpips_loss))
                    if flag_nan:
                        total_lpips_loss = torch.nan_to_num(total_lpips_loss, nan=0.0)

                    total_lpips_loss = total_lpips_loss.mean()  # Average over batch

                    loss += cfg.training.lpips_weight * total_lpips_loss

                # CellSAM feature alignment loss
                if cfg.model.cellSAM_feature_alignment_loss_weight > 0:
                    # This loss should be calculated only if the model has CellSAM conditioning is enabled
                    # whether directly use this loss will benefit the model may be left to future work given the limited training time and resources
                    num_channels = noise_pred.shape[1] if noise_pred.dim() == 4 else noise_pred.shape[0]

                    gt_if_feature = model_without_ddp.extract_if_features(if_imgs) # [B, 5, 256, H, W]
                    pred_if_feature = model_without_ddp.extract_if_features(noise_pred)

                    # Calculate the cosine similarity loss
                    cellSAM_loss = (1 - F.cosine_similarity(
                                    pred_if_feature.flatten(3),
                                    gt_if_feature.flatten(3),
                                    dim=-1)
                                ).mean()

                    if torch.isnan(cellSAM_loss) or torch.isinf(cellSAM_loss):
                        if local_rank == 0:
                            print(f"{Fore.RED}Warning: CellSAM feature alignment loss is NaN or Inf at step {total_steps}.")
                        cellSAM_loss = torch.tensor(0.0, device=device)
                    
                    # Calculate CellSAM feature alignment loss
                    loss += cfg.model.cellSAM_feature_alignment_loss_weight * cellSAM_loss

                if cfg.model.type.lower() == 'cellresdit' and cfg.model.dit_cellres.repa_cellsam:
                    # REPA-CellSAM alignment loss
                    # This is only for CellResDiT with REPA-CellSAM enabled
                    repa_alignment_loss = model_without_ddp.repa_alignment_loss(if_tensor=if_imgs, mode='dot')

                    if torch.isnan(repa_alignment_loss) or torch.isinf(repa_alignment_loss):
                        if local_rank == 0:
                            print(f"{Fore.RED}Warning: REPA-CellSAM alignment loss is NaN or Inf at step {total_steps}.")
                        repa_alignment_loss = torch.tensor(0.0, device=device)
                    
                    loss += cfg.training.dit_cellres.cellSAM_repa_loss_weight * repa_alignment_loss

                if local_rank == 0 and total_steps % cfg.training.log_interval == 0:
                    loss_info = f"Step {total_steps}, Loss: {loss:.4f}, MSE: {mse_loss:.4f}"
                    if cfg.training.lpips_weight > 0:
                        loss_info += f", LPIPS: {total_lpips_loss:.4f}"
                    if cfg.model.cellSAM_feature_alignment_loss_weight > 0:
                        loss_info += f", CellSAM Feature Alignment Loss: {cellSAM_loss:.4f}"
                    if cfg.model.type.lower() == 'cellresdit' and cfg.model.dit_cellres.repa_cellsam:
                        loss_info += f", REPA-CellSAM Alignment Loss: {repa_alignment_loss:.4f}"
                    print(cyan(loss_info))

                # For wandb tracking
                np_min = noise_pred.min().item()
                np_max = noise_pred.max().item()
                np_mean = noise_pred.mean().item()
                ni_min = noisy_input.min().item()
                ni_max = noisy_input.max().item()
                ni_mean = noisy_input.mean().item()
                t_min  = timestep.min().item()
                t_max  = timestep.max().item()
                t_mean = timestep.float().mean().item()

                if local_rank == 0:
                    summary_writer.add_scalar('train/noise_pred_min', np_min, total_steps)
                    summary_writer.add_scalar('train/noise_pred_max', np_max, total_steps)
                    summary_writer.add_scalar('train/noise_pred_mean', np_mean, total_steps)
                    summary_writer.add_scalar('train/noisy_input_min', ni_min, total_steps)
                    summary_writer.add_scalar('train/noisy_input_max', ni_max, total_steps)
                    summary_writer.add_scalar('train/noisy_input_mean', ni_mean, total_steps)
                    summary_writer.add_scalar('train/timestep_min', t_min, total_steps)
                    summary_writer.add_scalar('train/timestep_max', t_max, total_steps)
                    summary_writer.add_scalar('train/timestep_mean', t_mean, total_steps)

                    wandb.log({
                        "train/noise_pred_min": np_min,
                        "train/noise_pred_max": np_max,
                        "train/noise_pred_mean": np_mean,
                        "train/noisy_input_min": ni_min,
                        "train/noisy_input_max": ni_max,
                        "train/noisy_input_mean": ni_mean,
                        "train/timestep_min": t_min,
                        "train/timestep_max": t_max,
                        "train/timestep_mean": t_mean,
                        "train/total_loss(before ema scaling)": loss.item(),
                        "train/mse_loss": mse_loss.item(),
                        "train/lpips_loss": total_lpips_loss.item() if cfg.training.lpips_weight > 0 else 0.0,
                        "train/cellSAM_feature_alignment_loss": cellSAM_loss.item() if cfg.model.cellSAM_feature_alignment_loss_weight > 0 else 0.0,
                        "train/repa_alignment_loss": repa_alignment_loss.item() if cfg.model.type.lower() == 'cellresdit' and cfg.model.dit_cellres.repa_cellsam else 0.0,
                    }, step=total_steps)
                


            # check for NaN or Inf in loss, this might happen when using time-dependent MSE weights
            if torch.isnan(loss) or torch.isinf(loss):
                if local_rank == 0:
                    print(f"{Fore.RED}Warning: Loss is NaN or Inf at step {total_steps}. Skipping this step.{Fore.RESET}")
                continue

            # use scaler to scale the loss and backward
            scaler.scale(loss).backward()
            scaler.step(optimizer)

            if ema is not None and local_rank == 0:   # EMA update only on rank 0
                ema.update(model_without_ddp)

            scaler.update()
            lr_scheduler.step()

            # print GPU stats for slurm gpu monitoring
            if local_rank == 0 and total_steps % cfg.training.log_interval == 0:
                log_full_gpu_stats(f"step {total_steps}")

            total_steps += 1

            # Checkpointing at final step
            if total_steps >= cfg.training.num_steps:
                print(f"Reached the maximum number of training steps: {cfg.training.num_steps}. Stopping training.")

                # Save final checkpoint if needed
                if cfg.checkpointing.ckpt_save_final and local_rank == 0:
                    checkpoint = {
                        'model': model_without_ddp.state_dict(),
                        # 'optimizer': optimizer.state_dict(),
                        # 'scheduler': lr_scheduler.state_dict(),
                        # 'step': total_steps,
                        # 'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                    }
                    torch.save(checkpoint, os.path.join(cfg.training.checkpoint_dir, 'final_checkpoint.pth'))

                    # Save latest checkpoint with all the state_dicts
                    checkpoint_latest = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': lr_scheduler.state_dict(),
                        'step': total_steps,
                        'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                        'scaler': scaler.state_dict() if cfg.training.use_amp else None,
                    }
                    torch.save(checkpoint_latest, os.path.join(cfg.training.checkpoint_dir, 'latest_checkpoint.pth'))
                    print(f"Final checkpoint saved at step {total_steps} in {cfg.training.checkpoint_dir}")

                break  # Exit the inner loop if we reached the max steps
            
            # Save checkpoint at specified intervals
            if cfg.checkpointing.ckpt_save_interval > 0 and total_steps % cfg.checkpointing.ckpt_save_interval == 0:
                if local_rank == 0:
                    checkpoint = {
                        'model': model_without_ddp.state_dict(),
                        # 'optimizer': optimizer.state_dict(),
                        # 'scheduler': lr_scheduler.state_dict(),
                        # 'step': total_steps,
                        # 'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                    }
                    torch.save(checkpoint, os.path.join(cfg.training.checkpoint_dir, f'checkpoint_{total_steps}.pth'))

                    # Save latest checkpoint with all the state_dicts
                    checkpoint_latest = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': lr_scheduler.state_dict(),
                        'step': total_steps,
                        'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                        'scaler': scaler.state_dict() if cfg.training.use_amp else None,
                    }
                    torch.save(checkpoint_latest, os.path.join(cfg.training.checkpoint_dir, 'latest_checkpoint.pth'))
                    print(f"Checkpoint saved at step {total_steps}")

            # Save latest checkpoint at regular intervals
            if cfg.checkpointing.latest_checkpoint_update_interval > 0 and total_steps % cfg.checkpointing.latest_checkpoint_update_interval == 0:
                if local_rank == 0:
                    checkpoint_latest = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': lr_scheduler.state_dict(),
                        'step': total_steps,
                        'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                        'scaler': scaler.state_dict() if cfg.training.use_amp else None,
                    }
                    torch.save(checkpoint_latest, os.path.join(cfg.training.checkpoint_dir, 'latest_checkpoint.pth'))
                    print(f"Latest checkpoint updated at step {total_steps}")



            # Visualization if viz_interval is set
            if cfg.training.vis_training_interval > 0 and total_steps % cfg.training.vis_training_interval == 0 and local_rank == 0:
                print(f"Visualizing samples at step {total_steps}")
                # Detach, move to CPU, and convert to NumPy array before passing
                # IF gt Input 
                input_if_np = if_imgs[0].detach().cpu().numpy()
                visualize_multi_channel_sample(input_if_np, cfg.training.checkpoint_dir, total_steps, "input_if")
                
                # BF cond input 
                input_bf_np = bf_imgs[0].detach().cpu().numpy()
                visualize_multi_channel_sample(input_bf_np, cfg.training.checkpoint_dir, total_steps, "input_bf")

                # Noised Input
                noisy_input_np = noisy_input[0].detach().cpu().numpy()
                # only visualize the top 10 channels, avoid visualize cellSAM features
                if noisy_input_np.shape[0] > 10:
                    noisy_input_np = noisy_input_np[:10, :, :]
                timestep_np = timestep[0].detach().cpu().numpy() if isinstance(timestep, torch.Tensor) else timestep[0]
                visualize_multi_channel_sample(noisy_input_np, cfg.training.checkpoint_dir, total_steps, f"input_if_noised_{timestep_np}")

                # Training Result (noise_pred from your code)
                noise_pred_np = noise_pred[0].detach().cpu().numpy()
                visualize_multi_channel_sample(noise_pred_np, cfg.training.checkpoint_dir, total_steps, "pred")

                # Error visualization
                visualize_error_per_channel(noise_pred_np, input_if_np, cfg.training.checkpoint_dir, total_steps, "error_pred_vs_gt_if")

            # Validation 
            if cfg.training.val_interval > 0 and total_steps % cfg.training.val_interval == 0 and local_rank == 0:
                print(f"Validation at step {total_steps}...")

                save_vis_dir = os.path.join(cfg.training.checkpoint_dir, 'validation_vis', f'step_{total_steps}')

                if cfg.dataset.bf_channels == 1:
                    metrics = validate_CellResDM(
                        model=model_without_ddp,
                        cfg=cfg,
                        stage='val',  # 'val' or 'test'
                        save_vis_dir=save_vis_dir,
                        save_all_results=cfg.eval.save_all_results,
                        num_vis=2,
                        training=True,
                        direct_forward=True,  # Direct forward for validation
                    )
                elif cfg.dataset.bf_channels == 3:
                    metrics = validate_CellResDM_bf_3channel(
                        model=model_without_ddp,
                        cfg=cfg,
                        stage='val',  # 'val' or 'test'
                        save_vis_dir=save_vis_dir,
                        save_all_results=cfg.eval.save_all_results,
                        num_vis=2,
                        training=True,
                        direct_forward=True,  # Direct forward for validation
                    )
                else:
                    raise ValueError(f"Unsupported number of BF channels: {cfg.dataset.bf_channels}. "
                                     f"Supported values: 1 or 3.")

                log_dict = {
                    "val/mse" : metrics["MSE"],
                    "val/psnr": metrics["PSNR"],
                    "val/ssim": metrics["SSIM"],
                }

                # if "MSE_direct" in metrics and "PSNR_direct" in metrics and "SSIM_direct" in metrics:
                log_dict["val/mse_direct"] = metrics["MSE_direct"]
                log_dict["val/psnr_direct"] = metrics["PSNR_direct"]
                log_dict["val/ssim_direct"] = metrics["SSIM_direct"]


                # find all channel keys
                channel_keys = sorted([k for k in metrics if k.startswith("MSE_ch") and "_direct" not in k])

                for k in channel_keys:                         
                    ch = k.split("ch")[-1]                     
                    log_dict[f"val/mse/ch{ch}"]  = metrics[f"MSE_ch{ch}"]
                    log_dict[f"val/psnr/ch{ch}"] = metrics[f"PSNR_ch{ch}"]
                    log_dict[f"val/ssim/ch{ch}"] = metrics[f"SSIM_ch{ch}"]

                    # If direct-forward metrics exist for this channel
                    direct_key = f"MSE_ch{ch}_direct"
                    if direct_key in metrics:
                        log_dict[f"val/mse_direct/ch{ch}"]  = metrics[direct_key]
                        log_dict[f"val/psnr_direct/ch{ch}"] = metrics[f"PSNR_ch{ch}_direct"]
                        log_dict[f"val/ssim_direct/ch{ch}"] = metrics[f"SSIM_ch{ch}_direct"]

                if "MSE_direct" in metrics:
                    log_dict["val/mse_direct"]  = metrics["MSE_direct"]
                    log_dict["val/psnr_direct"] = metrics["PSNR_direct"]
                    log_dict["val/ssim_direct"] = metrics["SSIM_direct"]

                # ------- update wandb -------
                wandb.log(log_dict, step=total_steps)

            if local_rank == 0:
                summary_writer.add_scalar('train/loss', loss.item(), total_steps)
                summary_writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], total_steps)

                wandb.log({
                    "train/loss": loss.item(),
                    "train/lr": optimizer.param_groups[0]['lr']
                }, step=total_steps)

            
            if total_steps % cfg.training.log_interval == 0 and local_rank == 0:
                print(f"Step {total_steps}, Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        epoch += 1
        if local_rank == 0:
            print(f"Epoch {epoch} finished. Total steps: {total_steps}")


    print(f"Training finished. Results (if any) are in: {os.getcwd()}")

    if local_rank == 0:
        wandb.finish()
        summary_writer.flush()
        summary_writer.close()

def grad_l2(params):
    """L2-norm of a list/iterable of parameters (忽略 grad=None)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.
    return torch.sqrt(sum((g**2).sum() for g in grads)).item()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()