import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List
import numpy as np
import torch

# The same function used in evaluation pipeline for per-sample rescaling
def _rescale(img: np.ndarray) -> np.ndarray:
    """
    Rescale image to [0, 255] range based on its min and max values.
    The original image can be in range around [-10, 10], varying widely.

    This normalization is done per sample and per channel.
    """
    if img.ndim == 3:
        # If the image is a single channel, add batch dimension
        img = np.expand_dims(img, axis=0)
    assert img.ndim == 4, f"Expected image to be 4D array, got {img.ndim}D"

    # This is a per-sample, per-channel normalization
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            min_val = img[i, j].min()
            max_val = img[i, j].max()
            if max_val - min_val < 1e-6:
                # If the range is too small, return a constant image
                img[i, j] = np.zeros_like(img[i, j])
            else:
                img[i, j] = (img[i, j] - min_val) / (max_val - min_val)
    
    # Now img is in [0, 1] range
    # Scale to [0, 255]
    img = img * 255.0
    img = np.clip(img, 0, 255)  # Clamp to [0, 255]
    img = img.astype(np.float32)  # Ensure float type

    return img

def visualize_multi_channel_sample(images_tensor, output_dir, step, prefix):
    """
    Visualizes each channel of a multi-channel image tensor separately.

    Args:
        images_tensor (np.array): A NumPy array of the image tensor. 
                                  Expected shape: (channels, height, width) or (height, width) for grayscale.
        output_dir (str): The base directory to save the visualizations.
        step (int): The current training step, used for naming files.
        prefix (str): A prefix for the filenames (e.g., "gt", "input", "pred").
    """
    
    # Ensure the input is a NumPy array
    if not isinstance(images_tensor, np.ndarray):
        raise TypeError("Input 'images_tensor' must be a NumPy array.")

    # Create the visualization directory if it doesn't exist
    viz_dir = os.path.join(output_dir, "training_visualization")
    os.makedirs(viz_dir, exist_ok=True)

    # Handle grayscale images (single channel)
    if images_tensor.ndim == 2:
        num_channels = 1
        img_to_plot = images_tensor[np.newaxis, :, :] # Add a channel dimension for consistency
    elif images_tensor.ndim == 3:
        num_channels = images_tensor.shape[0]
        img_to_plot = images_tensor
    else:
        raise ValueError(f"Unsupported image tensor dimension: {images_tensor.ndim}. Expected 2 or 3.")

    # print(f"  Visualizing {num_channels} channels for {prefix} at step {step}...")

    for i in range(num_channels):
        channel_data = img_to_plot[i]
        
        # Normalize for visualization if not already in [0, 1] or [0, 255]
        # This simple normalization works for most cases, adjust if your data has specific ranges
        if channel_data.max() > 1.0 or channel_data.min() < 0.0:
            channel_data = (channel_data - channel_data.min()) / (channel_data.max() - channel_data.min())
        
        plt.figure(figsize=(6, 6))
        plt.imshow(channel_data, cmap='gray') # 'gray' colormap is good for single channel
        plt.title(f"{prefix} - Step {step} - Channel {i}")
        plt.axis('off')

        filename = os.path.join(viz_dir, f"step_{step}_{prefix}_channel_{i}.png")
        plt.savefig(filename)
        plt.close() # Close the figure to free up memory


def visualize_error_per_channel(prediction_tensor, gt_tensor, output_dir, step, prefix="error"):
    """
    Visualizes the absolute error between a prediction and ground truth, channel by channel.

    Args:
        prediction_tensor (np.array): NumPy array of the predicted image tensor.
                                      Expected shape: (channels, height, width).
        gt_tensor (np.array): NumPy array of the ground truth image tensor.
                              Expected shape: (channels, height, width).
        output_dir (str): The base directory to save the visualizations.
        step (int): The current training step, used for naming files.
        prefix (str): A prefix for the filenames (e.g., "error_if_pred").
    """
    
    # Ensure inputs are NumPy arrays
    if not isinstance(prediction_tensor, np.ndarray) or not isinstance(gt_tensor, np.ndarray):
        raise TypeError("Input tensors must be NumPy arrays.")

    # Ensure shapes match for element-wise operation
    if prediction_tensor.shape != gt_tensor.shape:
        raise ValueError(f"Shape mismatch: prediction_tensor {prediction_tensor.shape} vs gt_tensor {gt_tensor.shape}")

    # Create the visualization directory if it doesn't exist
    viz_dir = os.path.join(output_dir, "training_visualization")
    os.makedirs(viz_dir, exist_ok=True)

    num_channels = prediction_tensor.shape[0]
    # print(f"  Visualizing error for {num_channels} channels at step {step}...")

    # Calculate the absolute error
    # You might want to experiment with (pred - gt) directly to see positive/negative errors
    # or (pred - gt)**2 for squared error. Absolute error is often good for visualization.
    error_tensor = np.abs(prediction_tensor - gt_tensor) 

    for i in range(num_channels):
        channel_error = error_tensor[i]
        
        # Normalize for visualization. Error values can vary greatly,
        # so normalizing to [0,1] helps with consistent display.
        if channel_error.max() > 0: # Avoid division by zero if all errors are zero
            channel_error = (channel_error - channel_error.min()) / (channel_error.max() - channel_error.min())
        else:
            channel_error = np.zeros_like(channel_error) # If all errors are zero, just show black

        plt.figure(figsize=(6, 6))
        # 'hot' or 'jet' colormaps are good for showing intensity of error
        # 'viridis' or 'plasma' are also good perceptually uniform options
        plt.imshow(channel_error, cmap='viridis') 
        plt.colorbar(label='Normalized Absolute Error')
        plt.title(f"{prefix} - Step {step} - Channel {i}")
        plt.axis('off')

        filename = os.path.join(viz_dir, f"step_{step}_{prefix}_channel_{i}.png")
        plt.savefig(filename)
        plt.close() # Close the figure to free up memory

def _to_numpy(t: torch.Tensor) -> np.ndarray:
    """(B, C, H, W) or (C, H, W) → (C, H, W)  NumPy."""
    if not isinstance(t, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")
    return t.squeeze(0).detach().cpu().numpy()  # 去掉 batch 维


def _normalize(img: np.ndarray) -> np.ndarray:
    """ Normalize an image to the range [0, 1]. """
    vmin, vmax = float(img.min()), float(img.max())
    return (img - vmin) / (vmax - vmin + 1e-8)


def visualize_denoising_progress(
    model_predictions: List[torch.Tensor],
    denoised_images: List[torch.Tensor],
    gt_if: torch.Tensor,
    output_dir: str,
    global_step: int,
    prefix: str = "denoising",
):
    """
    Visualize the denoising process as a 5×T grid image (T = num_steps).

    Rows:
        0. Ground Truth (repeated T columns)
        1. Model prediction
        2. Denoised output
        3. |GT − prediction|  (absolute error)
        4. |GT − denoised  |  (absolute error)

    One large image is saved for each channel (total 5):
    """

    # ---------- 1. Basic checks ----------
    num_steps = len(model_predictions)
    assert len(denoised_images) == num_steps, f"Inconsistent list lengths for pred/denoised, got {len(model_predictions)} and {len(denoised_images)}"

    # check gt_if shape
    if len(gt_if.shape) not in [3, 4]:
        raise ValueError(f"gt_if should be a 3D or 4D tensor, got shape {gt_if.shape}")
    gt_np = _to_numpy(gt_if)                     # (C, H, W)

    if len(model_predictions[0].shape) == 4:
        # model_predictions is in (B, C, H, W) format, take the first one
        model_predictions = [p[0] for p in model_predictions]
    if len(denoised_images[0].shape) == 4:
        # denoised_images is in (B, C, H, W) format, take the first one
        denoised_images = [d[0] for d in denoised_images]
    
    preds_np = [_to_numpy(t) for t in model_predictions]   # list of (C, H, W) * T
    denos_np = [_to_numpy(t) for t in denoised_images]     # list of (C, H, W) * T
    C, H, W = gt_np.shape

    # gt has been normalized to [0, 255], but the others are not, so we normalize them for visualization
    preds_np = [_rescale(p) for p in preds_np]  # list of (C, H, W) * T
    denos_np = [_rescale(d) for d in denos_np]  # list of (C, H, W) * T

    # check whether preds are in a batch or not, if in a batch, only take the first one
    if len(preds_np) > 0 and isinstance(preds_np[0], np.ndarray) and preds_np[0].ndim == 4:
        # preds_np is in (B, C, H, W) format, take the first one
        preds_np = [p[0] for p in preds_np]
    if len(denos_np) > 0 and isinstance(denos_np[0], np.ndarray) and denos_np[0].ndim == 4:
        # denos_np is in (B, C, H, W) format, take the first one
        denos_np = [d[0] for d in denos_np]
    assert len(preds_np) == num_steps, f"Inconsistent length of preds_np list, got {len(preds_np)} and {num_steps}"
    assert len(denos_np) == num_steps, f"Inconsistent length of denos_np list, got {len(denos_np)} and {num_steps}"

    # ---------- 2. Output directory ----------
    viz_dir = Path(output_dir) / "denoising_visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 3. Draw one large image per channel ----------
    for c in range(C):
        fig, axes = plt.subplots(
            nrows=5,
            ncols=num_steps,
            # figsize=(num_steps * 2.4, 5 * 2.4),
            figsize=(num_steps * 1.2, 5 * 1.2),
            squeeze=False,
        )

        max_err_pred = max([np.abs(gt_np[c] - p[c]).max() for p in preds_np])
        max_err_deno = max([np.abs(gt_np[c] - d[c]).max() for d in denos_np])

        for t in range(num_steps):
            # GT
            axes[0, t].imshow(_normalize(gt_np[c]), cmap="gray")
            # prediction
            axes[1, t].imshow(_normalize(preds_np[t][c]), cmap="gray")
            # |GT - pred|
            err_pred = np.abs(gt_np[c] - preds_np[t][c])
            axes[2, t].imshow(err_pred, cmap="viridis", vmin=0, vmax=max_err_pred)
            # denoised
            axes[3, t].imshow(_normalize(denos_np[t][c]), cmap="gray")
            # |GT - denoised|
            err_deno = np.abs(gt_np[c] - denos_np[t][c])
            axes[4, t].imshow(err_deno, cmap="viridis", vmin=0, vmax=max_err_deno)

            # Column title: step ID
            axes[0, t].set_title(f"Step {t}", fontsize=9)

            # Remove axis ticks
            for r in range(5):
                axes[r, t].axis("off")

        # Row labels: only add once on column 0
        row_labels = ["GT", "Pred", "Denoised", "|GT-Pred|", "|GT-Deno|"]
        for r, lbl in enumerate(row_labels):
            axes[r, 0].set_ylabel(lbl, rotation=0, labelpad=35, fontsize=10, va="center")

        fig.tight_layout()
        save_path = viz_dir / f"step_{global_step}_{prefix}_channel_{c}.png"
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
