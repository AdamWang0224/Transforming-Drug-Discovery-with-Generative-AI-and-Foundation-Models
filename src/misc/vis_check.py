import cv2
import os

import os
import cv2
import numpy as np
import tifffile


def visualize_sample(img_np, save_dir, filename):
    """
    img_np: numpy.ndarray, shape [C, H, W], dtype float32,
            Already processed by ToTensor() + Normalize([0.5], [0.5]) → value range [-1, 1]
    save_dir: str, directory to save the image
    filename: str, file name to save, e.g., "sample.png"
    """
    # 1) De-normalize to [0, 1]
    img = img_np * 0.5 + 0.5

    # 2) Clip to [0, 1], then map to [0, 255] and convert to uint8
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255.0).astype(np.uint8)

    # 3) Change shape from [C, H, W] to [H, W, C]
    if len(img.shape) == 3:
        img = np.transpose(img, (1, 2, 0))

    # 4) Channel handling: remove last dimension for single-channel;
    #    for three channels, convert RGB → BGR
        if img.shape[2] == 1:
            img = img[:, :, 0]
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 5) Ensure save directory exists and write the image file
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    cv2.imwrite(path, img)



def normalize_to_uint8(img, percentiles=(1, 99)):
    """
    Normalize any numpy array img to uint8 [0,255] by clipping at given percentiles
    and scaling linearly.
    """
    flat = img.flatten()
    lower, upper = np.percentile(flat, percentiles)
    if upper == lower:
        return np.zeros_like(img, dtype=np.uint8)
    img = np.clip(img, lower, upper)
    img = (img - lower) / (upper - lower)
    return (img * 255).astype(np.uint8)


def visualize_tiff(path, save_dir=None, filename=None):
    """
    Read a TIFF file, normalize, and visualize/save it.

    Parameters:
        path (str): Path to the TIFF file.
        save_dir (str, optional): Directory to save the output image. If None, won't save.
        filename (str, optional): Filename for saving. Required if save_dir is given.
        show_window (bool): Whether to display the image in an OpenCV window.
    """
    # 1) Read TIFF
    img = tifffile.imread(path)  # nd-array

    # 2) Normalize to uint8
    img8 = normalize_to_uint8(img)

    # 3) Handle channel order
    # If shape is (C,H,W), transpose to (H,W,C)
    if img8.ndim == 3 and img8.shape[0] not in (1,3,4):
        img8 = np.transpose(img8, (1, 2, 0))

    # 4) Prepare display image
    if img8.ndim == 2:
        disp = img8  # grayscale
    else:
        # Drop alpha if present, then convert RGB->BGR
        if img8.shape[2] == 4:
            img8 = img8[:, :, :3]
        disp = cv2.cvtColor(img8, cv2.COLOR_RGB2BGR)

    # 6) Save to file
    if save_dir and filename:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, filename)
        cv2.imwrite(out_path, disp)

if __name__ == "__main__":
    tiff_path = "/home/xw453/data/hpc-work/thesis/data/cpg0000-jump-pilot_source4/images/BR00116991__2020-11-05T19_51_35-Measurement1/Images/r01c01f01p01-ch1sk1fk1fl1.tiff"
    
    for i in range(1,9):
        tiff_path_i = tiff_path.replace("ch1", f"ch{i}")
        print(tiff_path_i)
        if i <=5:
            filename = f"sample_if_{i}.png"
        else:
            filename = f"sample_bf_{i-5}.png"
        visualize_tiff(
            path=tiff_path_i,
            save_dir="./code_test/",
            filename=filename,
        )
