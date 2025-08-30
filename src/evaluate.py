from __future__ import annotations
import os
import time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchmetrics.functional import structural_similarity_index_measure as ssim
import wandb
from pathlib import Path
import hydra
from omegaconf import DictConfig
import cv2
import json

from src.dataset.dataset import CellPaintingDataset
from src.model.cellres_diffusion import CellResDM
from src.model.conv_unet_baseline import UNetModel_Conv
from src.model.deephcs import DeepHCS 
from src.model.cellres_dit import CellResDiT
from src.model.ema_model import ModelEMA, ModelEMA_UNetBaseline, ModelEMA_Pix2Pix
from src.utils.dist_utils import get_dist_info, init_dist, setup_for_distributed
from src.utils.visualization_utils import visualize_multi_channel_sample, visualize_error_per_channel, visualize_denoising_progress
from src.model.pix2pix_gan import Pix2Pix

os.environ['CUDA_VISIBLE_DEVICES'] = '0' # use only the first GPU for evaluation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _rescale(img: torch.Tensor) -> torch.Tensor:
    """
    Rescale image to [0, 255] range based on its min and max values.
    The original image can be in range around [-10, 10], varying widely.

    This normalization is done per sample and per channel.
    """
    if img.ndim == 3:
        # If the image is a single channel, add batch dimension
        img = img.unsqueeze(0)
    assert img.ndim == 4, f"Expected image to be 4D tensor, got {img.ndim}D"

    # This is a per-sample, per-channel normalization
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            min_val = img[i, j].min()
            max_val = img[i, j].max()
            if max_val - min_val < 1e-6:
                # If the range is too small, return a constant image
                img[i, j] = torch.zeros_like(img[i, j])
            else:
                img[i, j] = (img[i, j] - min_val) / (max_val - min_val)
    # Now img is in [0, 1] range
    # Scale to [0, 255]
    img = img * 255.0
    img = img.clamp(0, 255)  # Clamp to [0, 255]
    img = img.to(torch.float32)  # Ensure float type

    return img



@torch.no_grad()
def validate_unet_baseline(
    model,
    cfg,
    stage: str = "val",          # or "test"
    save_vis_dir: str | None = None,
    num_vis: int = 10,
    training: bool = False,
    txt_path=None,
    eval_batchsize: int = 1,
    pure_vis_dir_cellprofiler=None, # for CellProfiler visualization
    pure_vis_num_cellprofiler=None, # for CellProfiler visualization
    max_num_samples=None, # limit number of validation samples
                       ):

    """
    Validation function for plain CNN/ResBlock UNet:
    1. Loads BF / IF samples from CellPaintingDataset
    2. Performs direct inference: pred_if = model(bf_imgs)
    3. Computes MSE / PSNR / SSIM per channel and averaged
    4. (Optional) Saves visualizations of selected results

    Args
    ----
    model : torch.nn.Module
        Trained UNetBaseline model, forward: bf_imgs -> pred_if
    cfg : DictConfig / CfgNode
        Must include at least cfg.dataset (passed to CellPaintingDataset)
    stage : str
        "val" / "test"  — passed to the dataset
    save_vis_dir : str | Path | None
        If None, no visualizations are saved; otherwise save to this path
    num_vis : int
        Maximum number of samples to visualize
    training : bool
        If called during training loop, switch back to `model.train()` afterwards
    txt_path : str | Path | None
        If provided, write validation metrics to this text file
    eval_batchsize : int
        Batch size for evaluation, default is 1
    pure_vis_dir_cellprofiler : str | Path | None
        If provided, save CellProfiler visualizations of predictions and ground truth
    pure_vis_num_cellprofiler : int | None
        If provided, limit the number of CellProfiler visualizations to this number
    max_num_samples : int | None
        If provided, limit the number of validation samples to this number
    
    Returns
    -------
    metrics : dict[str, float]
        Includes MSE / PSNR / SSIM for each channel and their averages
    """
    device = next(model.parameters()).device
    model.eval()

    # --- dataset ---
    val_dataset = CellPaintingDataset(cfg.dataset, stage=stage)

    
    val_loader = DataLoader(val_dataset,
                    batch_size=eval_batchsize,
                    shuffle=False,
                    num_workers=cfg.data_loader.num_workers,
                    pin_memory=True)
    C = 5                                             # IF channel count
    mse_sum  = torch.zeros(C)
    psnr_sum = torch.zeros(C)
    ssim_sum = torch.zeros(C)
    n_images = 0

    pure_vis_flag = False
    if pure_vis_dir_cellprofiler is not None and pure_vis_num_cellprofiler is not None:
        # If CellProfiler visualization is needed, ensure directory exists
        pure_vis_flag = True
        pure_vis_dir_cellprofiler = Path(pure_vis_dir_cellprofiler)
        pure_vis_dir_cellprofiler.mkdir(parents=True, exist_ok=True)
        pur_vis_num = 0

    print(f"Validating UNet baseline on {len(val_dataset)} samples...")

    if txt_path is not None:
        # Make sure the directory exists
        txt_path = Path(txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        f_txt = open(txt_path, 'a', buffering=1<<20)
        flush_every = 50


    # for i, sample in enumerate(tqdm(val_dataset, desc="Validating UNet")):
    for i, sample in enumerate(tqdm(val_loader, desc="Validating UNet")):
        bf_imgs = sample["bf"].to(device)   # [B,C,H,W]  C==5
        gt_if   = sample["gt"].to(device)

        # Add batch dimension if needed
        if bf_imgs.ndim == 3:
            bf_imgs = bf_imgs.unsqueeze(0)
        if gt_if.ndim == 3:
            gt_if = gt_if.unsqueeze(0)

        # -------- Forward --------
        pred_if = model(bf_imgs)            # -> [B,C,H,W]

        # -------- Rescale to [0,255] --------
        pred_if = _rescale(pred_if)
        gt_if   = _rescale(gt_if)

        # -------- MSE & PSNR --------
        mse_batch  = F.mse_loss(pred_if, gt_if, reduction="none").mean((2, 3))  # [B,C]
        mse_sum   += mse_batch.sum(0).cpu()
        psnr_batch = 10 * torch.log10(255**2 / mse_batch)                          # [B,C]
        psnr_sum  += psnr_batch.sum(0).cpu()

        # -------- SSIM (loop over channels) --------
        ssim_batch_list = []
        for ch in range(C):
            ssim_ch = ssim(
                pred_if[:, ch:ch+1, ...],
                gt_if[:,   ch:ch+1, ...],
                data_range=255.0,
                reduction='none',
            )
            ssim_sum[ch] += ssim_ch.sum().cpu()
            ssim_batch_list.append(ssim_ch)

        n_images += pred_if.size(0)
        ssim_batch = torch.stack(ssim_batch_list, dim=1)      # (B,5)

        # -------- Visualization --------
        if save_vis_dir and i < num_vis:
            vis_root = Path(save_vis_dir)
            vis_root.mkdir(parents=True, exist_ok=True)

            pred_np = pred_if[0].detach().cpu().numpy()
            gt_np   = gt_if[0].detach().cpu().numpy()
            step_idx = n_images

            visualize_multi_channel_sample(pred_np, vis_root, step_idx, "pred_if")
            visualize_multi_channel_sample(gt_np,   vis_root, step_idx, "gt_if")
            visualize_error_per_channel(
                pred_np,
                gt_np,
                vis_root,
                step_idx,
                "error_pred_vs_gt_if",
            )

        # -------- CellProfiler visualization --------
        if pure_vis_flag and n_images < pure_vis_num_cellprofiler:
            pred_np = pred_if[0].detach().cpu().numpy()
            gt_np = gt_if[0].detach().cpu().numpy()

            # Save pred_if and gt_if per channel with cv2 as grayscale images
            for ch in range(C):
                # Save prediction
                pred_ch = pred_np[ch]
                pred_ch = pred_ch.astype(np.uint8)
                pred_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_pred_if_ch{ch}.png"
                cv2.imwrite(str(pred_path), pred_ch)

                # Save ground truth
                gt_ch = gt_np[ch]
                gt_ch = gt_ch.astype(np.uint8)
                gt_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_gt_if_ch{ch}.png"
                cv2.imwrite(str(gt_path), gt_ch)

            # save input BF image
            # Rescale to [0, 255]
            bf_imgs_vis = _rescale(bf_imgs)  # [B,C,H,W]
            bf_ch = bf_imgs_vis[0].detach().cpu().numpy()
            # all the channels are the same, so we can just save one
            bf_ch = bf_ch[0]
            bf_ch = bf_ch.astype(np.uint8)
            bf_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_bf_img.png"
            cv2.imwrite(str(bf_path), bf_ch)

        # -------- Log to TXT file --------
        if txt_path is not None:

            mse_batch_np = mse_batch.cpu().numpy()
            psnr_batch_np = psnr_batch.cpu().numpy()
            ssim_batch_np = ssim_batch.cpu().numpy()

            line = {
                "batch": i,
                "mse"  : mse_batch_np.mean().item(),
                "mse_per_channel": mse_batch_np.tolist(),  
                "psnr" : psnr_batch_np.mean().item(),
                "psnr_per_channel": psnr_batch_np.tolist(),  
                "ssim" : ssim_batch_np.mean().item(),
                "ssim_per_channel": ssim_batch_np.tolist(),
            }
            f_txt.write(json.dumps(line) + "\n")
            if i % flush_every == 0:
                f_txt.flush()

        if max_num_samples is not None and n_images >= max_num_samples:
            print(f"Reached max_num_samples={max_num_samples}, stopping validation early.")
            break

        
    # -------- Compute final metrics --------
    metrics = {}
    for ch in range(C):
        metrics[f"MSE_ch{ch}"]  = mse_sum[ch].item()  / n_images
        metrics[f"PSNR_ch{ch}"] = psnr_sum[ch].item() / n_images
        metrics[f"SSIM_ch{ch}"] = ssim_sum[ch].item() / n_images

    metrics["MSE"]  = mse_sum.mean().item()  / n_images
    metrics["PSNR"] = psnr_sum.mean().item() / n_images
    metrics["SSIM"] = ssim_sum.mean().item() / n_images

    # writing to txt file
    if txt_path is not None:
        f_txt.write(f"Overall metrics:\n")
        for k, v in metrics.items():
            f_txt.write(f"  {k}: {v:.4f}\n")

        f_txt.flush()
        f_txt.close()

    print("Validation finished:")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.4f}")

    if training:
        model.train()

    return metrics

@torch.no_grad()
def validate_CellResDM(model, 
                       cfg,
                       stage='val', # or 'test'
                       eval_batchsize=1,
                       save_vis_dir=None,
                       save_all_results=False,
                       num_vis=10,
                       training=False,
                       direct_forward=False,
                       txt_path=None,
                       pure_vis_dir_cellprofiler=None, 
                       pure_vis_num_cellprofiler=None, 
                       max_num_samples=None, 
                       ):
    """
    Evaluate the CellResDM model by sampling predictions and computing evaluation metrics.

    This function supports:
    - Validation on the CellPainting dataset using the denoising diffusion model `CellResDM`.
    - Metric computation (MSE, PSNR, SSIM) per channel and averaged over all channels.
    - Optional direct forward inference without sampling for comparison.
    - Optional visualization of predictions and errors.
    - Optional grayscale output of predictions for CellProfiler compatibility.
    - Optional logging to a text file for long-running evaluation.

    Args:
        model (torch.nn.Module): The trained CellResDM model with `.sample()` and `.derect_forward_for_generation()` methods.
        cfg (DictConfig): Configuration object. Must contain `cfg.dataset` and `cfg.eval`.
        stage (str): Dataset split to evaluate on. Either "val" or "test".
        eval_batchsize (int): Batch size for evaluation.
        save_vis_dir (str or Path, optional): If provided, visualizations are saved to this directory.
        save_all_results (bool): Whether to save intermediate denoising steps during sampling.
        num_vis (int): Max number of samples to visualize.
        training (bool): If True, will restore model to training mode after evaluation.
        direct_forward (bool): If True, also compute metrics using direct forward inference.
        txt_path (str or Path, optional): If provided, writes metrics to a text file in JSON format.
        pure_vis_dir_cellprofiler (str or Path, optional): Directory to save grayscale outputs for CellProfiler.
        pure_vis_num_cellprofiler (int, optional): Number of CellProfiler-compatible samples to save.
        max_num_samples (int, optional): Early stopping condition after processing this many samples.

    Returns:
        metrics (dict): Dictionary containing per-channel and overall MSE / PSNR / SSIM metrics.
                        If `direct_forward=True`, includes separate metrics with `_direct` suffix.
    """
    device = next(model.parameters()).device
    model.eval()
    val_dataset = CellPaintingDataset(cfg.dataset, stage=stage)

    val_loader = DataLoader(val_dataset,
                    batch_size=eval_batchsize,
                    shuffle=False,
                    num_workers=cfg.data_loader.num_workers,
                    pin_memory=True)


    # ------- Initialize metrics -------
    C = 5                       # channel number for IF images
    mse_sum  = torch.zeros(C)  
    psnr_sum = torch.zeros(C)
    ssim_sum = torch.zeros(C)
    n_images = 0
    
    # # whether to save CellProfiler-compatible visualizations
    pure_vis_flag = False
    if pure_vis_dir_cellprofiler is not None and pure_vis_num_cellprofiler is not None:
        # ensure output directory exists
        pure_vis_flag = True
        pure_vis_dir_cellprofiler = Path(pure_vis_dir_cellprofiler)
        pure_vis_dir_cellprofiler.mkdir(parents=True, exist_ok=True)
        pur_vis_num = 0

    if direct_forward:
        # for direct inference comparison (non-sampling)
        mse_sum_direct = torch.zeros(C)
        psnr_sum_direct = torch.zeros(C)
        ssim_sum_direct = torch.zeros(C)
        n_images_direct = 0

    print(f"Validating CellResDM on {len(val_dataset)} samples...")

    # Will write validation results to a text file if txt_path is provided,
    # in case the evaluation is long and may be interrupted.
    if txt_path is not None:
        # Make sure the directory exists
        txt_path = Path(txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        f_txt = open(txt_path, 'a', buffering=1<<20)
        flush_every = 50

    for i, sample in enumerate(tqdm(val_loader, desc="Validating CellResDM")):
        # Prepare the input data
        if_imgs = sample['gt'].to(device) # IF images, [B, C=5, H, W]
        bf_imgs = sample['bf'].to(device) # BF images, [B, C=5, H, W]

        if bf_imgs.ndim == 3:
            # If bf_imgs is a single image, add batch dimension
            bf_imgs = bf_imgs.unsqueeze(0)
        if if_imgs.ndim == 3:
            # If if_imgs is a single image, add batch dimension
            if_imgs = if_imgs.unsqueeze(0)

        assert if_imgs.shape[1] == C, \
            f"Expected {C} channels in IF images, got {if_imgs.shape[1]}"
 
        # ------ Inference: sample predictions ------ 
        pred_if = model.sample(bf_imgs,
                               num_inference_steps=cfg.eval.num_steps,
                               strength=cfg.eval.strength,
                               save_all_results=save_all_results)
        
        if isinstance(pred_if, dict):
            model_predictions = pred_if['model_output_list']
            denoised_images = pred_if['denoised_images_list']
            pred_if = pred_if['result']


        # Add batch dimension if needed
        if pred_if.ndim == 3:
            pred_if = pred_if.unsqueeze(0)

        # ------ Rescale to [0,255] ------
        pred_if = _rescale(pred_if)
        gt_if   = _rescale(if_imgs)

        # -- MSE & PSNR --
        mse_batch = F.mse_loss(pred_if, gt_if, reduction='none')  # [B, C, H, W]
        mse_batch = mse_batch.mean(dim=(2, 3))                    # [B, C]
        mse_sum  += mse_batch.sum(dim=0).cpu()                    

        psnr_batch = 10 * torch.log10(255**2 / mse_batch)         # [B, C]
        psnr_sum += psnr_batch.sum(dim=0).cpu()

        # -- SSIM --
        ssim_batch_list = []

        for ch in range(C):
            ssim_ch = ssim(
                        pred_if[:, ch:ch+1, ...],
                        gt_if[:, ch:ch+1, ...],
                        data_range=255.0,
                        reduction="none")

            ssim_sum[ch] += ssim_ch.sum().cpu()

            if ssim_ch.dim() == 0:
                ssim_ch = ssim_ch.unsqueeze(0)

            ssim_batch_list.append(ssim_ch)   # len = C shape [B]
            ssim_batch = torch.stack(ssim_batch_list, dim=0).transpose(0, 1)  # [B, C]

        n_images += pred_if.shape[0]

        # # --- Write metrics to text file ---
        if txt_path is not None:
            mse_batch_np = mse_batch.cpu().numpy()
            psnr_batch_np = psnr_batch.cpu().numpy()
            ssim_batch_np = ssim_batch.cpu().numpy()

            line = {
                "batch": i,
                "mse"  : mse_batch_np.mean().item(),
                "mse_per_channel": mse_batch_np.tolist(),  
                "psnr" : psnr_batch_np.mean().item(),
                "psnr_per_channel": psnr_batch_np.tolist(),  
                "ssim" : ssim_batch_np.mean().item(),
                "ssim_per_channel": ssim_batch_np.tolist(),  
            }
            f_txt.write(json.dumps(line) + "\n")
            if i % flush_every == 0:
                f_txt.flush()

        # ------- Visualization -------
        if save_vis_dir and i < num_vis:

            if save_all_results:
                visualize_denoising_progress(
                    model_predictions=model_predictions,
                    denoised_images=denoised_images,
                    gt_if=gt_if[0],          # Only visualize the first sample in the batch
                    output_dir=save_vis_dir,
                    global_step=n_images,
                    prefix=stage,
                )

            vis_root = Path(save_vis_dir)
            vis_root.mkdir(parents=True, exist_ok=True)

            # First sample in the batch
            pred_np = pred_if[0].detach().cpu().numpy()   # shape: (C, H, W)
            gt_np   = gt_if[0].detach().cpu().numpy()

            # Save multi-channel visualizations
            step_idx = n_images
            visualize_multi_channel_sample(pred_np, vis_root, step_idx, "pred_if")
            visualize_multi_channel_sample(gt_np,   vis_root, step_idx, "gt_if")

            # Save error visualization
            visualize_error_per_channel(
                pred_np,
                gt_np,
                vis_root,
                step_idx,
                "error_pred_vs_gt_if",
            )

        else:
            # If finish viualization, we can set save_all_results to False to save memory
            save_all_results = False


        # ------- save prediction with cv2 for later CellProfiler Analysis -------
        if pure_vis_flag and n_images < pure_vis_num_cellprofiler:
            pred_np = pred_if[0].detach().cpu().numpy()
            gt_np = gt_if[0].detach().cpu().numpy()

            # Save pred_if and gt_if per channel with cv2 as grayscale images
            for ch in range(C):
                # Save prediction
                pred_ch = pred_np[ch]
                pred_ch = pred_ch.astype(np.uint8)
                pred_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_pred_if_ch{ch}.png"
                cv2.imwrite(str(pred_path), pred_ch)

                # Save ground truth
                gt_ch = gt_np[ch]
                gt_ch = gt_ch.astype(np.uint8)
                gt_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_gt_if_ch{ch}.png"
                cv2.imwrite(str(gt_path), gt_ch)

            # save input BF image
            # Rescale to [0, 255]
            bf_imgs_vis = _rescale(bf_imgs)  # [B,C,H,W]
            bf_ch = bf_imgs_vis[0].detach().cpu().numpy()
            # all the channels are the same, so we can just save one
            bf_ch = bf_ch[0]  # Take the first channel
            bf_ch = bf_ch.astype(np.uint8)
            bf_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_bf_img.png"
            cv2.imwrite(str(bf_path), bf_ch)

        if direct_forward:
            pred_if_direct = model.derect_forward_for_generation(bf_imgs)
            pred_if_direct = _rescale(pred_if_direct)

            # Compute metrics for direct forward inference
            mse_batch_direct = F.mse_loss(pred_if_direct, gt_if, reduction='none')
            mse_batch_direct = mse_batch_direct.mean(dim=(2, 3))  # [B, C]
            mse_sum_direct += mse_batch_direct.sum(dim=0).cpu()
            psnr_batch_direct = 10 * torch.log10(255**2 / mse_batch_direct)  # [B, C]
            psnr_sum_direct += psnr_batch_direct.sum(dim=0).cpu()

            # -- SSIM --
            ssim_batch_list_direct = []
            for ch in range(C):
                ssim_ch_direct = ssim(pred_if_direct[:, ch:ch+1, ...],
                                      gt_if[:, ch:ch+1, ...],
                                      data_range=255.0,
                                      reduction='none')
                ssim_sum_direct[ch] += ssim_ch_direct.sum().cpu()
                if ssim_ch_direct.dim() == 0:
                    ssim_ch_direct = ssim_ch_direct.unsqueeze(0)
                ssim_batch_list_direct.append(ssim_ch_direct)  # len = C，元素 shape [B]
            ssim_ch_direct = torch.stack(ssim_batch_list_direct, dim=0).transpose(0, 1)

            n_images_direct += pred_if_direct.shape[0]

            # # --- Write metrics to text file ---
            if txt_path is not None:
                mse_batch_direct_np = mse_batch_direct.cpu().numpy()
                psnr_batch_direct_np = psnr_batch_direct.cpu().numpy()
                ssim_batch_direct_np = ssim_ch_direct.cpu().numpy()

                line = {
                    "batch": i,
                    "mse_direct": mse_batch_direct_np.mean().item(),
                    "mse_per_channel_direct": mse_batch_direct_np.tolist(),  
                    "psnr_direct": psnr_batch_direct_np.mean().item(),
                    "psnr_per_channel_direct": psnr_batch_direct_np.tolist(),  
                    "ssim_direct": ssim_batch_direct_np.mean().item(),
                    "ssim_per_channel_direct": ssim_batch_direct_np.tolist(),
                }
                f_txt.write(json.dumps(line) + "\n")



            if save_vis_dir and i < num_vis:
                # Save direct forward inference results
                vis_root = Path(save_vis_dir)
                vis_root.mkdir(parents=True, exist_ok=True)

                pred_np_direct = pred_if_direct[0].detach().cpu().numpy()
                gt_np_direct = gt_if[0].detach().cpu().numpy()

                step_idx = n_images_direct
                visualize_multi_channel_sample(pred_np_direct, vis_root, step_idx, "pred_if_direct")

                visualize_error_per_channel(
                    pred_np_direct,
                    gt_np_direct,
                    vis_root,
                    step_idx,
                    "error_pred_vs_gt_if_direct",
                )

            if pure_vis_flag and n_images < pure_vis_num_cellprofiler:
                pred_np_direct = pred_if_direct[0].detach().cpu().numpy()
                gt_np_direct = gt_if[0].detach().cpu().numpy()

                # Save pred_if_direct and gt_if per channel with cv2 as grayscale images
                for ch in range(C):
                    # Save prediction
                    pred_ch_direct = pred_np_direct[ch]
                    pred_ch_direct = pred_ch_direct.astype(np.uint8)
                    pred_path_direct = pure_vis_dir_cellprofiler / f"EvalSample_{n_images_direct}_pred_if_ch{ch}_direct.png"
                    cv2.imwrite(str(pred_path_direct), pred_ch_direct)

        # If max_num_samples is set, stop early
        if max_num_samples is not None and n_images >= max_num_samples:
            print(f"Reached max_num_samples={max_num_samples}, stopping validation early.")
            break


    # ------- Summarize metrics -------
    metrics = {}
    for ch in range(C):
        metrics[f"MSE_ch{ch}"]  =  mse_sum[ch].item()  / n_images
        metrics[f"PSNR_ch{ch}"] = psnr_sum[ch].item() / n_images
        metrics[f"SSIM_ch{ch}"] = ssim_sum[ch].item() / n_images

    metrics["MSE"]  = mse_sum.mean().item()  / n_images
    metrics["PSNR"] = psnr_sum.mean().item() / n_images
    metrics["SSIM"] = ssim_sum.mean().item() / n_images

    # writing to txt file
    if txt_path is not None:
        f_txt.write(f"Overall metrics:\n")
        for k, v in metrics.items():
            f_txt.write(f"  {k}: {v:.4f}\n")


    if direct_forward:
        for ch in range(C):
            metrics[f"MSE_ch{ch}_direct"]  = mse_sum_direct[ch].item() / n_images_direct
            metrics[f"PSNR_ch{ch}_direct"] = psnr_sum_direct[ch].item() / n_images_direct
            metrics[f"SSIM_ch{ch}_direct"] = ssim_sum_direct[ch].item() / n_images_direct

        metrics["MSE_direct"]  = mse_sum_direct.mean().item() / n_images_direct
        metrics["PSNR_direct"] = psnr_sum_direct.mean().item() / n_images_direct
        metrics["SSIM_direct"] = ssim_sum_direct.mean().item() / n_images_direct

        if txt_path is not None:
            f_txt.write(f"Overall direct forward metrics:\n")
            for k, v in metrics.items():
                if k.endswith("_direct"):
                    f_txt.write(f"  {k}: {v:.4f}\n")
    
    # Close the text file if it was opened
    if txt_path is not None:
        f_txt.flush()  
        f_txt.close()


    print("Validation finished:")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.4f}")

    if training:
        # set the model back to training mode
        model.train()

    return metrics

@torch.no_grad()
def validate_CellResDM_bf_3channel(model, 
                       cfg,
                       stage='val', # or 'test'
                       eval_batchsize=1,
                       save_vis_dir=None,
                       save_all_results=False,
                       num_vis=10,
                       training=False,
                       direct_forward=False,
                       txt_path=None,
                       pure_vis_dir_cellprofiler=None, 
                       pure_vis_num_cellprofiler=None, 
                       max_num_samples=None, 
                       ):
    """
    Validate the CellResDM model by sampling and visualizing results
    """
    device = next(model.parameters()).device
    model.eval()
    val_dataset = CellPaintingDataset(cfg.dataset, stage=stage)

    val_loader = DataLoader(val_dataset,
                    batch_size=eval_batchsize,
                    shuffle=False,
                    num_workers=cfg.data_loader.num_workers,
                    pin_memory=True)


    # ------- Initialize metrics -------
    C_gt   = 5          # ground-truth IF channel
    REPEAT = 3

    mse_sum  = torch.zeros(REPEAT, C_gt)   # [3,5]
    psnr_sum = torch.zeros(REPEAT, C_gt)
    ssim_sum = torch.zeros(REPEAT, C_gt)
    n_images = 0
    
    pure_vis_flag = False
    if pure_vis_dir_cellprofiler is not None and pure_vis_num_cellprofiler is not None:
        pure_vis_flag = True
        pure_vis_dir_cellprofiler = Path(pure_vis_dir_cellprofiler)
        pure_vis_dir_cellprofiler.mkdir(parents=True, exist_ok=True)
        pur_vis_num = 0

    if direct_forward:
        mse_sum_direct = torch.zeros(REPEAT, C_gt)
        psnr_sum_direct = torch.zeros(REPEAT, C_gt)
        ssim_sum_direct = torch.zeros(REPEAT, C_gt)
        n_images_direct = 0

    print(f"Validating CellResDM on {len(val_dataset)} samples...")

    # Will write validation results to a text file if txt_path is provided, in case the evaluation is long and may be interrupted.
    if txt_path is not None:
        # Make sure the directory exists
        txt_path = Path(txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        f_txt = open(txt_path, 'a', buffering=1<<20)
        flush_every = 50

    # for i, sample in enumerate(tqdm(val_dataset, desc="Validating CellResDM")):
    for i, sample in enumerate(tqdm(val_loader, desc="Validating CellResDM")):
        # Prepare the input data
        if_imgs = sample['gt'].to(device) # IF images, [B, C=5, H, W]
        bf_imgs = sample['bf'].to(device) # BF images, [B, C=5, H, W]

        if bf_imgs.ndim == 3:
            # If bf_imgs is a single image, add batch dimension
            bf_imgs = bf_imgs.unsqueeze(0)
        if if_imgs.ndim == 3:
            # If if_imgs is a single image, add batch dimension
            if_imgs = if_imgs.unsqueeze(0)

        # Construct bf_imgs and if_imgs to 3*5 channels
        B, C_bf, H, W = bf_imgs.shape
        assert C_bf == 3, \
            f"Expected bf_imgs to have 3 channels, got {C_bf} channels"
        
        # We need to repeat every channel 3 times, likr [6,7,8] -> [6,6,6,6,6,...,8,8,8,8,8]
        bf15 = (
            bf_imgs.unsqueeze(2)        
                .repeat(1, 1, 5, 1, 1)  
                .reshape(B, 15, H, W)
        )
        bf_input = bf15.contiguous()

        if15 = if_imgs.repeat(1, 3, 1, 1)  # (B, 5*3, H, W) = (B, 15, H, W)
        if_imgs_viz = if15.contiguous()
        
        # ------ Sample predictions ------
        pred_if = model.sample(bf_input,
                               num_inference_steps=cfg.eval.num_steps,
                               strength=cfg.eval.strength,
                               save_all_results=save_all_results)
        
        if isinstance(pred_if, dict):
            model_predictions = pred_if['model_output_list']
            denoised_images = pred_if['denoised_images_list']
            pred_if = pred_if['result']


        # Add batch dimension if needed
        if pred_if.ndim == 3:
            pred_if = pred_if.unsqueeze(0)

        # ------ Scale to [0,255] ------
        pred_if = _rescale(pred_if)
        gt_if   = _rescale(if_imgs)

        # ---------- reshape ----------
        B, _, H, W = pred_if.shape
        pred = pred_if.view(B, REPEAT, C_gt, H, W)                  # (B,3,5,H,W)
        gt_rep = gt_if.unsqueeze(1).expand(-1, REPEAT, -1, -1, -1)


        # ----- MSE & PSNR -----
        mse_all  = F.mse_loss(pred, gt_rep, reduction='none')   # (B,3,5,H,W)
        mse_all  = mse_all.mean(dim=(3,4))                                  # (B,3,5)
        psnr_all = 10 * torch.log10(255**2 / mse_all)                       # (B,3,5)

        # SSIM
        ssim_rep = []
        for r in range(REPEAT):
            ssim_chs = []
            for ch in range(C_gt):
                ssim_val = ssim(pred[:, r, ch:ch+1], gt_rep[:, r, ch:ch+1],
                                data_range=255.0, reduction='none')
                ssim_chs.append(ssim_val)
            ssim_rep.append(torch.stack(ssim_chs, dim=1))   # (B,5)
        ssim_all = torch.stack(ssim_rep, dim=1)             # (B,3,5)

        # ---- Sum metrics across batch ----
        for r in range(REPEAT):
            mse_sum [r] += mse_all [:, r].sum(dim=0).cpu()   # (5)
            psnr_sum[r] += psnr_all[:, r].sum(dim=0).cpu()
            ssim_sum[r] += ssim_all[:, r].sum(dim=0).cpu()

        n_images += B

        # ---------- Write metrics to text file ----------
        if txt_path is not None:
            mse_batch  = mse_all.mean(dim=1)  # (B,5)
            psnr_batch = psnr_all.mean(dim=1)
            ssim_batch = ssim_all.mean(dim=1)

            mse_np  = mse_batch .cpu().numpy()
            psnr_np = psnr_batch.cpu().numpy()
            ssim_np = ssim_batch.cpu().numpy()

            mse_grp  = mse_all.mean(dim=0).cpu().numpy()   # (3,5)
            psnr_grp = psnr_all.mean(dim=0).cpu().numpy()
            ssim_grp = ssim_all.mean(dim=0).cpu().numpy()

            line = {
                "batch": i,
                "mse"  : mse_np.mean().item(),
                "mse_per_channel"  : mse_np.mean(0).tolist(),
                "psnr" : psnr_np.mean().item(),
                "psnr_per_channel" : psnr_np.mean(0).tolist(),
                "ssim" : ssim_np.mean().item(),
                "ssim_per_channel" : ssim_np.mean(0).tolist(),

                "mse_group0"  : mse_grp[0].mean().item(),
                "mse_group1"  : mse_grp[1].mean().item(),
                "mse_group2"  : mse_grp[2].mean().item(),
                "psnr_group0" : psnr_grp[0].mean().item(),
                "psnr_group1" : psnr_grp[1].mean().item(),
                "psnr_group2" : psnr_grp[2].mean().item(),
                "ssim_group0" : ssim_grp[0].mean().item(),
                "ssim_group1" : ssim_grp[1].mean().item(),
                "ssim_group2" : ssim_grp[2].mean().item(),

                "mse_group0_per_channel"  : mse_grp[0].tolist(),  
                "mse_group1_per_channel"  : mse_grp[1].tolist(),  
                "mse_group2_per_channel"  : mse_grp[2].tolist(),  
                "psnr_group0_per_channel" : psnr_grp[0].tolist(), 
                "psnr_group1_per_channel" : psnr_grp[1].tolist(), 
                "psnr_group2_per_channel" : psnr_grp[2].tolist(), 
                "ssim_group0_per_channel" : ssim_grp[0].tolist(), 
                "ssim_group1_per_channel" : ssim_grp[1].tolist(), 
                "ssim_group2_per_channel" : ssim_grp[2].tolist(), 
            }
            f_txt.write(json.dumps(line) + "\n")
            if i % flush_every == 0:
                f_txt.flush()



        # ------- plttlib visualization -------
        if save_vis_dir and i < num_vis:

            if save_all_results:
                visualize_denoising_progress(
                    model_predictions=model_predictions,
                    denoised_images=denoised_images,
                    gt_if=gt_if[0],
                    output_dir=save_vis_dir,
                    global_step=n_images,
                    prefix=stage,
                )

            vis_root = Path(save_vis_dir)
            vis_root.mkdir(parents=True, exist_ok=True)

            pred_np = pred_if[0].detach().cpu().numpy()   # shape: (C, H, W)
            gt_np   = gt_if[0].detach().cpu().numpy()

            step_idx = n_images
            visualize_multi_channel_sample(pred_np, vis_root, step_idx, "pred_if")
            visualize_multi_channel_sample(gt_np,   vis_root, step_idx, "gt_if")


            visualize_error_per_channel(
                pred_np,
                gt_np.repeat(3, axis=0),
                vis_root,
                step_idx,
                "error_pred_vs_gt_if",
            )

        else:
            # If finish viualization, we can set save_all_results to False to save memory
            save_all_results = False


        # ------- save prediction with cv2 for later CellProfiler Analysis -------
        if pure_vis_flag and n_images < pure_vis_num_cellprofiler:
            pred_np = pred_if[0].detach().cpu().numpy()
            gt_np = gt_if[0].detach().cpu().numpy()

            # Save pred_if and gt_if per channel with cv2 as grayscale images
            for ch in range(C_gt*REPEAT):
                # Save prediction
                pred_ch = pred_np[ch]
                pred_ch = pred_ch.astype(np.uint8)
                pred_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_pred_if_ch{ch}.png"
                cv2.imwrite(str(pred_path), pred_ch)

            for ch in range(C_gt):
                # Save ground truth
                gt_ch = gt_np[ch]
                gt_ch = gt_ch.astype(np.uint8)
                gt_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_gt_if_ch{ch}.png"
                cv2.imwrite(str(gt_path), gt_ch)

            # save input BF image
            # Rescale to [0, 255]
            bf_imgs_vis = _rescale(bf_imgs)  # [B,C,H,W]
            bf_ch = bf_imgs_vis[0].detach().cpu().numpy()
            # with 3 channels, we need to save all the channel as they are different
            for ch in range(C_bf):
                bf_ch_single = bf_ch[ch]
                bf_ch_single = bf_ch_single.astype(np.uint8)
                bf_path = pure_vis_dir_cellprofiler / f"EvalSample_{n_images}_bf_img_ch{ch}.png"
                cv2.imwrite(str(bf_path), bf_ch_single)

        if direct_forward:
            pred_if_direct = model.derect_forward_for_generation(bf_input)
            pred_if_direct = _rescale(pred_if_direct)
            
            # Reshape pred_if_direct to (B, 3, 5, H, W)
            B, _, H, W = pred_if_direct.shape
            pred_if_direct = pred_if_direct.view(B, REPEAT, C_gt, H, W)

            # (B,3,5,H,W) = (B,3,5,H,W)
            mse_all_direct  = F.mse_loss(pred_if_direct, gt_rep, reduction='none')   # (B,3,5,H,W)
            mse_all_direct  = mse_all_direct.mean(dim=(3,4))                                  # (B,3,5)
            psnr_all_direct = 10 * torch.log10(255**2 / mse_all_direct)                       # (B,3,5)

            ssim_rep_direct = []
            for r in range(REPEAT):
                ssim_chs_direct = []
                for ch in range(C_gt):
                    ssim_val = ssim(pred_if_direct[:, r, ch:ch+1], gt_rep[:, r, ch:ch+1],
                                    data_range=255.0,
                                    reduction='none')
                    ssim_chs_direct.append(ssim_val)
                ssim_rep_direct.append(torch.stack(ssim_chs_direct, dim=1))   # (B,5)
            ssim_all_direct = torch.stack(ssim_rep_direct, dim=1)             # (B,3,5)

            for r in range(REPEAT):
                mse_sum_direct [r] += mse_all_direct [:, r].sum(dim=0).cpu()   # (5)
                psnr_sum_direct[r] += psnr_all_direct[:, r].sum(dim=0).cpu()
                ssim_sum_direct[r] += ssim_all_direct[:, r].sum(dim=0).cpu()
            n_images_direct += B


            if txt_path is not None:
                mse_batch_direct  = mse_all_direct.mean(dim=1)  # (B,5)
                psnr_batch_direct = psnr_all_direct.mean(dim=1)
                ssim_batch_direct = ssim_all_direct.mean(dim=1)
                mse_np_direct  = mse_batch_direct .cpu().numpy()
                psnr_np_direct = psnr_batch_direct.cpu().numpy()
                ssim_np_direct = ssim_batch_direct.cpu().numpy()

                mse_grp_direct  = mse_all_direct.mean(dim=0).cpu().numpy()   # (3,5)
                psnr_grp_direct = psnr_all_direct.mean(dim=0).cpu().numpy()
                ssim_grp_direct = ssim_all_direct.mean(dim=0).cpu().numpy()

                line = {
                    "batch": i,
                    "mse_direct"  : mse_np_direct.mean().item(),
                    "mse_per_channel_direct"  : mse_np_direct.mean(0).tolist(),
                    "psnr_direct" : psnr_np_direct.mean().item(),
                    "psnr_per_channel_direct" : psnr_np_direct.mean(0).tolist(),
                    "ssim_direct" : ssim_np_direct.mean().item(),
                    "ssim_per_channel_direct" : ssim_np_direct.mean(0).tolist(),

                    "mse_group0_direct"  : mse_grp_direct[0].mean().item(),
                    "mse_group1_direct"  : mse_grp_direct[1].mean().item(),
                    "mse_group2_direct"  : mse_grp_direct[2].mean().item(),
                    "psnr_group0_direct" : psnr_grp_direct[0].mean().item(),
                    "psnr_group1_direct" : psnr_grp_direct[1].mean().item(),
                    "psnr_group2_direct" : psnr_grp_direct[2].mean().item(),
                    "ssim_group0_direct" : ssim_grp_direct[0].mean().item(),
                    "ssim_group1_direct" : ssim_grp_direct[1].mean().item(),
                    "ssim_group2_direct" : ssim_grp_direct[2].mean().item(),

                    "mse_group0_per_channel_direct"  : mse_grp_direct[0].tolist(),
                    "mse_group1_per_channel_direct"  : mse_grp_direct[1].tolist(),
                    "mse_group2_per_channel_direct"  : mse_grp_direct[2].tolist(),
                    "psnr_group0_per_channel_direct" : psnr_grp_direct[0].tolist(),
                    "psnr_group1_per_channel_direct" : psnr_grp_direct[1].tolist(),
                    "psnr_group2_per_channel_direct" : psnr_grp_direct[2].tolist(),
                    "ssim_group0_per_channel_direct" : ssim_grp_direct[0].tolist(),
                    "ssim_group1_per_channel_direct" : ssim_grp_direct[1].tolist(),
                    "ssim_group2_per_channel_direct" : ssim_grp_direct[2].tolist(),
                }
                f_txt.write(json.dumps(line) + "\n")
                if i % flush_every == 0:
                    f_txt.flush()

            if save_vis_dir and i < num_vis:
                vis_root = Path(save_vis_dir)
                vis_root.mkdir(parents=True, exist_ok=True)

                pred_np_direct = pred_if_direct[0].detach().cpu().numpy()
                # Reshape from (REPEAT, C, H, W) to (C * REPEAT, H, W)
                pred_np_direct = pred_np_direct.reshape(-1, H, W)  # (
                gt_np_direct = gt_if[0].detach().cpu().numpy()

                step_idx = n_images_direct
                visualize_multi_channel_sample(pred_np_direct, vis_root, step_idx, "pred_if_direct")
                # visualize_multi_channel_sample(gt_np_direct, vis_root, step_idx, "gt_if_direct")

                visualize_error_per_channel(
                    pred_np_direct,
                    gt_np_direct.repeat(3, axis=0),
                    vis_root,
                    step_idx,
                    "error_pred_vs_gt_if_direct",
                )

            if pure_vis_flag and n_images < pure_vis_num_cellprofiler:

                pred_np_direct = pred_if_direct[0].detach().cpu().numpy()
                # Reshape from (REPEAT, C, H, W) to (C * REPEAT, H, W)
                pred_np_direct = pred_np_direct.reshape(-1, H, W)  # (C * REPEAT, H, W)
                gt_np_direct = gt_if[0].detach().cpu().numpy()

                # Save pred_if_direct and gt_if per channel with cv2 as grayscale images
                for ch in range(C_gt * REPEAT):
                    # Save prediction
                    pred_ch_direct = pred_np_direct[ch]
                    pred_ch_direct = pred_ch_direct.astype(np.uint8)
                    pred_path_direct = pure_vis_dir_cellprofiler / f"EvalSample_{n_images_direct}_pred_if_ch{ch}_direct.png"
                    cv2.imwrite(str(pred_path_direct), pred_ch_direct)

        if max_num_samples is not None and n_images >= max_num_samples:
            print(f"Reached max_num_samples={max_num_samples}, stopping validation early.")
            break


    # ------- Compute overall metrics -------
    metrics = {}
    for ch in range(C_gt):
        metrics[f"MSE_ch{ch}"]  = mse_sum[:,ch].sum().item()  / (n_images * REPEAT)
        metrics[f"PSNR_ch{ch}"] = psnr_sum[:,ch].sum().item() / (n_images * REPEAT)
        metrics[f"SSIM_ch{ch}"] = ssim_sum[:,ch].sum().item() / (n_images * REPEAT)

    metrics["MSE"]  = mse_sum .sum().item() / (n_images * REPEAT * C_gt)
    metrics["PSNR"] = psnr_sum.sum().item() / (n_images * REPEAT * C_gt)
    metrics["SSIM"] = ssim_sum.sum().item() / (n_images * REPEAT * C_gt)

    metrics["MSE_group0"]  = mse_sum[0].mean().item() / n_images
    metrics["MSE_group1"]  = mse_sum[1].mean().item() / n_images
    metrics["MSE_group2"]  = mse_sum[2].mean().item() / n_images
    metrics["PSNR_group0"] = psnr_sum[0].mean().item() / n_images
    metrics["PSNR_group1"] = psnr_sum[1].mean().item() / n_images
    metrics["PSNR_group2"] = psnr_sum[2].mean().item() / n_images
    metrics["SSIM_group0"] = ssim_sum[0].mean().item() / n_images
    metrics["SSIM_group1"] = ssim_sum[1].mean().item() / n_images
    metrics["SSIM_group2"] = ssim_sum[2].mean().item() / n_images

    # writing to txt file
    if txt_path is not None:
        f_txt.write(f"Overall metrics:\n")
        for k, v in metrics.items():
            f_txt.write(f"  {k}: {v:.4f}\n")


    if direct_forward:
        for ch in range(C_gt):
                metrics[f"MSE_ch{ch}_direct"]  = (
                    mse_sum_direct[:, ch].sum().item()  / (n_images_direct * REPEAT)
                )
                metrics[f"PSNR_ch{ch}_direct"] = (
                    psnr_sum_direct[:, ch].sum().item() / (n_images_direct * REPEAT)
                )
                metrics[f"SSIM_ch{ch}_direct"] = (
                    ssim_sum_direct[:, ch].sum().item() / (n_images_direct * REPEAT)
        )


        metrics["MSE_direct"]  = (
            mse_sum_direct.sum().item()  / (n_images_direct * REPEAT * C_gt)
        )
        metrics["PSNR_direct"] = (
            psnr_sum_direct.sum().item() / (n_images_direct * REPEAT * C_gt)
        )
        metrics["SSIM_direct"] = (
            ssim_sum_direct.sum().item() / (n_images_direct * REPEAT * C_gt)
        )

        metrics["MSE_group0_direct"]  = mse_sum_direct[0].mean().item() / n_images_direct
        metrics["MSE_group1_direct"]  = mse_sum_direct[1].mean().item() / n_images_direct
        metrics["MSE_group2_direct"]  = mse_sum_direct[2].mean().item() / n_images_direct
        metrics["PSNR_group0_direct"] = psnr_sum_direct[0].mean().item() / n_images_direct
        metrics["PSNR_group1_direct"] = psnr_sum_direct[1].mean().item() / n_images_direct
        metrics["PSNR_group2_direct"] = psnr_sum_direct[2].mean().item() / n_images_direct
        metrics["SSIM_group0_direct"] = ssim_sum_direct[0].mean().item() / n_images_direct
        metrics["SSIM_group1_direct"] = ssim_sum_direct[1].mean().item() / n_images_direct
        metrics["SSIM_group2_direct"] = ssim_sum_direct[2].mean().item() / n_images_direct
        
        if txt_path is not None:
            f_txt.write(f"Overall direct forward metrics:\n")
            for k, v in metrics.items():
                if k.endswith("_direct"):
                    f_txt.write(f"  {k}: {v:.4f}\n")
    
    if txt_path is not None:
        f_txt.flush()  
        f_txt.close()


    print("Validation finished:")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.4f}")

    if training:
        # set the model back to training mode
        model.train()

    return metrics

@hydra.main(config_path="../configs", 
            config_name="main", 
            version_base=None)
def evaluate(cfg: DictConfig):
    """
    Run evaluation on a (trained) CellResDM checkpoint.
    """

    # -----------------------------
    # device & DDP
    # -----------------------------
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    cfg.ddp.local_rank = local_rank

    if cfg.ddp.launcher == "none":
        cfg.ddp.distributed = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        cfg.ddp.distributed = True
        dist_params = dict(backend="nccl")
        init_dist(cfg.ddp.launcher, **dist_params)
        device = torch.device(f"cuda:{local_rank}")

    # -----------------------------
    # Model
    # -----------------------------
    if cfg.model.type.lower() == "cellresdm":
        model = CellResDM(cfg).to(device)
    elif cfg.model.type.lower() == 'unet_baseline':
        model = UNetModel_Conv(**cfg.model.unet_baseline).to(device)
    elif cfg.model.type.lower() == 'deephcs':
        model = DeepHCS(**cfg.model.deephcs).to(device)
    elif cfg.model.type.lower() == 'cellresdit':
        model = CellResDiT(cfg).to(device)
    elif cfg.model.type.lower() == 'pix2pix':
        model = Pix2Pix(cfg.model.pix2pix).to(device)
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")
    
    model.eval()

    # -----------------------------
    # checkpoint
    # -----------------------------
    assert cfg.eval.ckpt_path is not None, "cfg.eval.ckpt_path must be set!"

    map_loc = {"cuda:%d" % 0: "cuda:%d" % local_rank} if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(cfg.eval.ckpt_path, map_location=map_loc)

    # EMA
    if cfg.model.ema.enable and cfg.eval.use_ema and ("ema" in ckpt) and ckpt["ema"] is not None:
        if cfg.model.type.lower() == "cellresdm" or cfg.model.type.lower() == "cellresdit":
            ema = ModelEMA(model, cfg, device="cpu")
            ema.load_state_dict(ckpt["ema"])
            print("Loaded EMA weights for evaluation")
            model = ema.ema.to(device)
            model.eval()
        elif cfg.model.type.lower() == "pix2pix":
            ema = ModelEMA_Pix2Pix(
                model=model,
                pix2pix_cfg=cfg.model.pix2pix,
                decay=cfg.model.ema.decay,
                device=cfg.model.ema.device,
            )
            ema.load_state_dict(ckpt["ema"])
            print("Loaded EMA weights for evaluation")
            model = ema.ema.to(device)
            model.eval()
        else:
            unet_cfg = cfg.model.unet_baseline if cfg.model.type.lower() == 'unet_baseline' else cfg.model.deephcs
            ema = ModelEMA_UNetBaseline(
                model=model,                       
                unet_cfg=unet_cfg,
                name=cfg.model.type.lower(),  # 'unet_baseline' or 'deephcs'                 
                decay = cfg.model.ema.decay,
                device = cfg.model.ema.device,
            )
            ema.load_state_dict(ckpt["ema"])
            print("Loaded EMA weights for evaluation")
            model = ema.ema.to(device)
            model.eval()
    else:
        print("Loading model weights from checkpoint")
        model.load_state_dict(ckpt["model"], strict=False)

    # DataParallel / DDP
    if not cfg.ddp.distributed and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # -----------------------------
    # Validation
    # -----------------------------
    if cfg.model.type.lower() == "cellresdm" or cfg.model.type.lower() == "cellresdit":
        if cfg.dataset.bf_channels == 1:
            metrics = validate_CellResDM(
                model=model,
                cfg=cfg,
                stage=cfg.eval.stage,  # 'val' or 'test'
                eval_batchsize=cfg.data_loader.test.batch_size,
                save_vis_dir=cfg.eval.save_vis_dir if cfg.eval.save_vis_dir else None,
                save_all_results=cfg.eval.save_all_results,
                num_vis=cfg.eval.num_vis,
                training=False,  
                direct_forward=True, 
                txt_path=cfg.eval.txt_path if cfg.eval.txt_path else None,
                pure_vis_dir_cellprofiler=cfg.eval.pure_vis_dir_cellprofiler if cfg.eval.pure_vis_dir_cellprofiler else None,
                pure_vis_num_cellprofiler=cfg.eval.pure_vis_num_cellprofiler if cfg.eval.pure_vis_num_cellprofiler else None,
                max_num_samples=cfg.eval.max_num_samples if cfg.eval.max_num_samples is not None else None,
            )
        elif cfg.dataset.bf_channels == 3:
            metrics = validate_CellResDM_bf_3channel(
                model=model,
                cfg=cfg,
                stage=cfg.eval.stage,  # 'val' or 'test'
                eval_batchsize=cfg.data_loader.test.batch_size,
                save_vis_dir=cfg.eval.save_vis_dir if cfg.eval.save_vis_dir else None,
                save_all_results=cfg.eval.save_all_results,
                num_vis=cfg.eval.num_vis,
                training=False,  
                direct_forward=True, 
                txt_path=cfg.eval.txt_path if cfg.eval.txt_path else None,
                pure_vis_dir_cellprofiler=cfg.eval.pure_vis_dir_cellprofiler if cfg.eval.pure_vis_dir_cellprofiler else None,
                pure_vis_num_cellprofiler=cfg.eval.pure_vis_num_cellprofiler if cfg.eval.pure_vis_num_cellprofiler else None,
                max_num_samples=cfg.eval.max_num_samples if cfg.eval.max_num_samples is not None else None,
            )

    elif cfg.model.type.lower() == "unet_baseline" or cfg.model.type.lower() == "deephcs" or cfg.model.type.lower() == "pix2pix":
        metrics = validate_unet_baseline(
            model=model,
            cfg=cfg,
            stage=cfg.eval.stage,  # 'val' or 'test'
            eval_batchsize=cfg.data_loader.test.batch_size,
            save_vis_dir=cfg.eval.save_vis_dir if cfg.eval.save_vis_dir else None,
            num_vis=cfg.eval.num_vis,
            training=False, 
            txt_path=cfg.eval.txt_path if cfg.eval.txt_path else None,
            pure_vis_dir_cellprofiler=cfg.eval.pure_vis_dir_cellprofiler if cfg.eval.pure_vis_dir_cellprofiler else None,
            pure_vis_num_cellprofiler=cfg.eval.pure_vis_num_cellprofiler if cfg.eval.pure_vis_num_cellprofiler else None,
            max_num_samples=cfg.eval.max_num_samples if cfg.eval.max_num_samples is not None else None,
        )
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")

    if cfg.ddp.distributed:
        torch.distributed.barrier()


if __name__ == "__main__":
    evaluate()