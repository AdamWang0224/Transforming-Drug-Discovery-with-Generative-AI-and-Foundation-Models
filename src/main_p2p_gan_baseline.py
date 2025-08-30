from __future__ import annotations
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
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
from src.model.ema_model import ModelEMA_Pix2Pix
from src.model.pix2pix_gan import Pix2Pix, VGGPerceptualLoss

from src.evaluate import validate_unet_baseline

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

    # If True, this will enable the cudnn auto-tuner to find the best algorithm to use for your hardware,
    # but it may lead to non-deterministic results.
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
    if cfg.model.type.lower() == 'pix2pix':
        model = Pix2Pix(cfg.model.pix2pix).to(device)
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}. \
                          This script is designed for Pix2Pix model only.")
    
    if local_rank == 0:
        print(model)
    scaler = GradScaler(enabled=cfg.training.use_amp)       
    
    # multi-gpu
    if cfg.ddp.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model.to(device),
            device_ids=[cfg.ddp.local_rank],
            output_device=cfg.ddp.local_rank)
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
            ema = ModelEMA_Pix2Pix(
                model=model_without_ddp,                       
                pix2pix_cfg=cfg.model.pix2pix,
                decay = cfg.model.ema.decay,
                device = cfg.model.ema.device,
            )        

    # --------------------------------
    # optimizer
    # --------------------------------
    if cfg.optimizer.type.lower() == 'adam':
        optimizer_G = optim.Adam(
            model.module.netG.parameters() if cfg.ddp.distributed else model.netG.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )
        optimizer_D = optim.Adam(
            model.module.netD.parameters() if cfg.ddp.distributed else model.netD.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )
    elif cfg.optimizer.type.lower() == 'adamw':
        optimizer_G = optim.AdamW(
            model.module.netG.parameters() if cfg.ddp.distributed else model.netG.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )
        optimizer_D = optim.AdamW(
            model.module.netD.parameters() if cfg.ddp.distributed else model.netD.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )

    # Only init wandb if local_rank is 0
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
        if 'optimizer_D' in checkpoint and 'step' in checkpoint and 'epoch' in checkpoint and \
                cfg.checkpointing.resume_optimizer:
            print('Load optimizer D')
            optimizer_D.load_state_dict(checkpoint['optimizer'])
            start_step = checkpoint['step']
            start_epoch = checkpoint['epoch']
        
        if 'optimizer_G' in checkpoint and cfg.checkpointing.resume_optimizer:
            print('Load optimizer G')
            optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        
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
    lr_scheduler_D = torch.optim.lr_scheduler.OneCycleLR(optimizer_D, cfg.optimizer.lr, cfg.training.num_steps + 10,
                                                       pct_start=0.05,
                                                       cycle_momentum=False,
                                                       anneal_strategy='cos',
                                                       last_epoch=last_epoch,
                                                       )
    
    lr_scheduler_G = torch.optim.lr_scheduler.OneCycleLR(optimizer_G, cfg.optimizer.lr, cfg.training.num_steps + 10,
                                                       pct_start=0.05,
                                                       cycle_momentum=False,
                                                       anneal_strategy='cos',
                                                       last_epoch=last_epoch,
                                                       )
    
    if cfg.checkpointing.resume and cfg.checkpointing.resume_optimizer:
        assert 'scheduler_D' in checkpoint and 'scheduler_G' in checkpoint, \
            "Checkpoint must contain 'scheduler_D' and 'scheduler_G' when resuming training with optimizer."
        print('Load learning rate scheduler')
        lr_scheduler_D.load_state_dict(checkpoint['scheduler_D'])
        lr_scheduler_G.load_state_dict(checkpoint['scheduler_G'])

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

    # lpips_loss_fn = lpips.LPIPS(net='vgg').to(device)
    perc_loss_fn = VGGPerceptualLoss(resize=True).to(device)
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




            ###################################
            # Discriminator step
            ###################################
            with autocast(enabled=cfg.training.use_amp):
                set_requires_grad(model_without_ddp.netD, True)  # Enable gradients for discriminator
                optimizer_D.zero_grad()

                # Generate fake IF images from BF images
                fake_if = model_without_ddp.netG(bf_imgs)  # Generate fake IF images from BF images (cut the gradient for G)

                # Discriminator prediction on fake and real IF images
                pred_fake = model_without_ddp.netD(torch.cat([bf_imgs, fake_if], dim=1).detach())  # Discriminator prediction on fake IF images
                loss_D_fake = model_without_ddp.criterionGAN(pred_fake, False)  # GAN loss for discriminator

                # Discriminator prediction on real IF images
                pred_real = model_without_ddp.netD(torch.cat([bf_imgs, if_imgs], dim=1))  # Discriminator prediction on real IF images
                loss_D_real = model_without_ddp.criterionGAN(pred_real, True)  # GAN loss for real IF images

                loss_D = (loss_D_fake + loss_D_real) * 0.5  # Average the losses

                if local_rank == 0 and total_steps % cfg.training.log_interval == 0:
                    # if cfg.training.lpips_weight > 0:
                    #     print(f"Step {otal_steps}, Total Loss: {loss:.4f}, MSE: {mse_loss:.4f}, LPIPS: {total_lpips_loss:.4f}")
                    # else:
                    print(f"Step {total_steps}, "
                          f"Loss D: {loss_D.item():.4f}, "
                          f"Loss D Fake: {loss_D_fake.item():.4f}, "
                          f"Loss D Real: {loss_D_real.item():.4f}")
                    
            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)
            lr_scheduler_D.step()

            #####################################
            # Generator step
            #####################################
            with autocast(enabled=cfg.training.use_amp):
                set_requires_grad(model_without_ddp.netD, False)  # Enable gradients for discriminator

                optimizer_G.zero_grad()
                fake_if = model_without_ddp.netG(bf_imgs)  # Generate fake IF images from BF images
                if_pred = model_without_ddp.netD(torch.cat([bf_imgs, fake_if], dim=1))
                loss_G_GAN = model_without_ddp.criterionGAN(if_pred, True)  # GAN loss for generator
                loss_G_L1 = model_without_ddp.criterionL1(fake_if, if_imgs) * model_without_ddp.lambda_L1  # L1 loss

                loss_G = loss_G_GAN + loss_G_L1  # Total generator loss

                # ---------- VGG perceptual ----------
                if cfg.model.pix2pix.lambda_perc > 0:
                    loss_G_perc = 0
                    for ch in range(5):
                        fake_3 = fake_if[:, ch:ch+1].repeat(1,3,1,1)
                        real_3 = if_imgs[:, ch:ch+1].repeat(1,3,1,1)

                        # original range is [-1, 1], but VGGPerceptualLoss expects [0, 1]
                        loss_G_perc += perc_loss_fn((fake_3+1)/2, (real_3+1)/2)   

                    loss_G_perc /= 5        # average over channels
                    loss_G = loss_G_GAN + loss_G_L1 + cfg.model.pix2pix.lambda_perc * loss_G_perc

                if local_rank == 0 and total_steps % cfg.training.log_interval == 0:
                    print_info = f"Step {total_steps}, "
                    print_info += f"Loss G: {loss_G.item():.4f}, "
                    print_info += f"Loss G GAN: {loss_G_GAN.item():.4f}, "
                    print_info += f"Loss G L1: {loss_G_L1.item():.4f}"
                    if cfg.model.pix2pix.lambda_perc > 0:
                        print_info += f", Loss G Perc: {loss_G_perc.item():.4f}"
                    print(print_info)
                    # print(f"Step {total_steps}, "
                    #       f"Loss G: {loss_G.item():.4f}, "
                    #       f"Loss G GAN: {loss_G_GAN.item():.4f}, "
                    #       f"Loss G L1: {loss_G_L1.item():.4f}")


                # For wandb tracking
                ip_min = fake_if.min().item()
                ip_max = fake_if.max().item()
                ip_mean = fake_if.mean().item()
                

                if local_rank == 0:
                    summary_writer.add_scalar('train/if_pred_min', ip_min, total_steps)
                    summary_writer.add_scalar('train/if_pred_max', ip_max, total_steps)
                    summary_writer.add_scalar('train/if_pred_mean', ip_mean, total_steps)
                    summary_writer.add_scalar('train/loss_G', loss_G.item(), total_steps)
                    summary_writer.add_scalar('train/loss_G_GAN', loss_G_GAN.item(), total_steps)
                    summary_writer.add_scalar('train/loss_G_L1', loss_G_L1.item(), total_steps)
                    summary_writer.add_scalar('train/loss_D', loss_D.item(), total_steps)
                    summary_writer.add_scalar('train/loss_D_fake', loss_D_fake.item(), total_steps)
                    summary_writer.add_scalar('train/loss_D_real', loss_D_real.item(), total_steps)
                    if cfg.model.pix2pix.lambda_perc > 0:
                        summary_writer.add_scalar('train/VGG_perceptual_loss', loss_G_perc.item(), total_steps)

                    wandb.log({
                        "train/if_pred_min": ip_min,
                        "train/if_pred_max": ip_max,
                        "train/if_pred_mean": ip_mean,
                        "train/loss_G": loss_G.item(),
                        "train/loss_G_GAN": loss_G_GAN.item(),
                        "train/loss_G_L1": loss_G_L1.item(),
                        "train/loss_D": loss_D.item(),
                        "train/loss_D_fake": loss_D_fake.item(),
                        "train/loss_D_real": loss_D_real.item(),
                        "train/VGG_perceptual_loss": loss_G_perc.item() if cfg.model.pix2pix.lambda_perc > 0 else 0.0,
                    }, step=total_steps)
            
            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)
            lr_scheduler_G.step()

            if ema is not None and local_rank == 0:   # Only update EMA in the main process
                ema.update(model_without_ddp)

            scaler.update()

            # 8) print GPU stats for slurm gpu monitoring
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
                        'ema': ema.state_dict() if ema is not None else None,
                    }
                    torch.save(checkpoint, os.path.join(cfg.training.checkpoint_dir, 'final_checkpoint.pth'))

                    # Save latest checkpoint with all the state_dicts
                    checkpoint_latest = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer_G': optimizer_G.state_dict(),
                        'optimizer_D': optimizer_D.state_dict(),
                        'scheduler_G': lr_scheduler_G.state_dict(),
                        'scheduler_D': lr_scheduler_D.state_dict(),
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
                        'ema': ema.state_dict() if ema is not None else None,
                    }
                    torch.save(checkpoint, os.path.join(cfg.training.checkpoint_dir, f'checkpoint_{total_steps}.pth'))

                    # Save latest checkpoint with all the state_dicts
                    checkpoint_latest = {
                        'model': model_without_ddp.state_dict(),
                        'optimizer_G': optimizer_G.state_dict(),
                        'optimizer_D': optimizer_D.state_dict(),
                        'scheduler_G': lr_scheduler_G.state_dict(),
                        'scheduler_D': lr_scheduler_D.state_dict(),
                        'step': total_steps,
                        'epoch': epoch,
                        'ema': ema.state_dict() if ema is not None else None,
                        'scaler': scaler.state_dict() if cfg.training.use_amp else None,
                    }
                    torch.save(checkpoint_latest, os.path.join(cfg.training.checkpoint_dir, 'latest_checkpoint.pth'))
                    print(f"Checkpoint saved at step {total_steps}")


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

                # Training Result (noise_pred from your code)
                noise_pred_np = fake_if[0].detach().cpu().numpy()
                visualize_multi_channel_sample(noise_pred_np, cfg.training.checkpoint_dir, total_steps, "pred_if")

                # Error visualization
                visualize_error_per_channel(noise_pred_np, input_if_np, cfg.training.checkpoint_dir, total_steps, "error_pred_vs_gt_if")

            # Validation 
            if cfg.training.val_interval > 0 and total_steps % cfg.training.val_interval == 0 and local_rank == 0:
                print(f"Validation at step {total_steps}...")

                save_vis_dir = os.path.join(cfg.training.checkpoint_dir, 'validation_vis_baseline', f'step_{total_steps}')
                metrics = validate_unet_baseline(
                    model=model_without_ddp.netG,  # Use the generator for validation
                    cfg=cfg,
                    stage='val',  # 'val' or 'test'
                    save_vis_dir=save_vis_dir,
                    num_vis=2,
                    training=True,
                )

                # print("==== Evaluation metrics ====")
                # for k, v in metrics.items():
                #     print(f"{k:>8}: {v:.4f}")

                # wandb logging for validation metrics
                # wandb.log({
                #     "val/psnr": metrics.get('PSNR', 0.0),
                #     "val/ssim": metrics.get('SSIM', 0.0),
                #     "val/mse": metrics.get('MSE', 0.0),
                # }, step=total_steps)
                log_dict = {
                    "val/mse" : metrics["MSE"],
                    "val/psnr": metrics["PSNR"],
                    "val/ssim": metrics["SSIM"],
                }


                channel_ids = [k for k in metrics if k.startswith("MSE_ch")]
                for cid_key in channel_ids:
                    ch = cid_key.split("ch")[-1]
                    log_dict[f"val/mse/ch{ch}"]  = metrics[f"MSE_ch{ch}"]
                    log_dict[f"val/psnr/ch{ch}"] = metrics[f"PSNR_ch{ch}"]
                    log_dict[f"val/ssim/ch{ch}"] = metrics[f"SSIM_ch{ch}"]


                wandb.log(log_dict, step=total_steps)


            if local_rank == 0:
                summary_writer.add_scalar('train/loss_G', loss_G.item(), total_steps)
                summary_writer.add_scalar('train/loss_D', loss_D.item(), total_steps)
                summary_writer.add_scalar('train/lr_G', optimizer_G.param_groups[0]['lr'], total_steps)
                summary_writer.add_scalar('train/lr_D', optimizer_D.param_groups[0]['lr'], total_steps)

                wandb.log({
                    "train/lr_G": optimizer_G.param_groups[0]['lr'],
                    "train/lr_D": optimizer_D.param_groups[0]['lr'],
                }, step=total_steps)

        epoch += 1
        if local_rank == 0:
            print(f"Epoch {epoch} finished. Total steps: {total_steps}")


    print(f"Training finished. Results (if any) are in: {os.getcwd()}")

    if local_rank == 0:
        wandb.finish()
        summary_writer.flush()
        summary_writer.close()

def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
    Parameters:
        nets (network list)   -- a list of networks
        requires_grad (bool)  -- whether the networks require gradients or not
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad



if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()