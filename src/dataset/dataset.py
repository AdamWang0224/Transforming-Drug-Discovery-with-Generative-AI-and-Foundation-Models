import tifffile as tiff
from tifffile import imread
from torch.utils.data import Dataset
import torch
import os
import numpy as np
from torchvision import transforms
from PIL import Image

# Define the dataset lists
A549 = ['BR00116991__2020-11-05T19_51_35-Measurement1/',
        'BR00116992__2020-11-05T21_31_31-Measurement1/',
        'BR00116993__2020-11-05T23_11_39-Measurement1/',
        'BR00116994__2020-11-06T00_59_44-Measurement1/', 
        'BR00118041__2020-11-05T03_24_00-Measurement1/',
        ]

U2OS = ['BR00116995__2020-11-06T02_41_05-Measurement1/',
        'BR00117024__2020-11-06T04_20_37-Measurement1/',
        'BR00117025__2020-11-06T06_00_19-Measurement1/',
        'BR00117026__2020-11-06T07_39_45-Measurement1/',
        'BR00118045__2020-11-03T05_49_34-Measurement1/',
        ]

class CellPaintingDataset(Dataset):
    def __init__(self, cfg, stage='train'):
        self.cell_type = cfg.cell_type
        self.stage = stage
        self.cutoff = cfg.cutoff
        self.data_dir = cfg.data_dir
        self.image_size = cfg.image_size
        self.bf_channels = cfg.bf_channels
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size[0], self.image_size[1])),
            transforms.ToTensor(),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize([0.5], [0.5]),
        ])

        assert self.cell_type in ['U2OS', 'A549', 'both'], f"Invalid cell type: {self.cell_type}"
        assert self.stage in ['train', 'val', 'test'], f"Invalid stage: {self.stage}"

        # Define the subfolders based on the cell type and stage
        if self.cell_type == 'U2OS':
            # U2OS
            if self.stage == 'train' or self.stage == 'val':
                subfolders = U2OS[:3]
            if self.stage == 'test':
                subfolders = A549
        elif self.cell_type == 'A549':
            # A549
            if self.stage == 'train' or self.stage == 'val':
                subfolders = A549[:3]
            if self.stage == 'test':
                subfolders = U2OS
        elif self.cell_type == 'both':
            # U2OS + A549
            if self.stage == 'train' or self.stage == 'val':
                subfolders = A549[:3] + U2OS[:3]
            if self.stage == 'test':
                subfolders = A549[3:] + U2OS[3:]

        # Define a image list which contains the paths to all different data samples
        # Each sample should contain 8 images (5 IF channels + 3 BF channels)
        self.img_list = []
        for folder in subfolders:
            image_dir = os.path.join(self.data_dir, folder, 'Images')
            image_files = os.listdir(image_dir)
            
            # Extract sample IDs (assuming format: ID-xxx.png)
            sample_ids = [fname.split('-')[0] for fname in image_files if '-' in fname]
            unique_ids = list(np.unique(sample_ids))
            
            if 'Index.idx.xml' in unique_ids:
                unique_ids.remove('Index.idx.xml')
            
            self.img_list += [os.path.join(image_dir, sid) for sid in unique_ids]

        if self.stage == 'val':
            self.img_list = self.img_list[:10]
        elif self.stage == 'train':
            # To avoid that val set is included in the train set, which is not a good practice (But the CellResDM open source code does this)
            self.img_list = self.img_list[10:] 

    
    def normalize(self, img):
        """
        Normalize an image by clipping intensity values at the lower and upper percentiles,
        then scaling the result to the [0, 255] range.

        Parameters:
            img (np.ndarray): Input grayscale or single-channel image.

        Returns:
            np.ndarray: Normalized image in uint8 format.
        """
        lower = np.percentile(img, self.cutoff)
        upper = np.percentile(img, 100 - self.cutoff)

        img_clipped = np.clip(img, lower, upper)

        min_val = np.min(img_clipped)
        max_val = np.max(img_clipped)
        denom = max_val - min_val

        if denom == 0:
            print("Warning: Image has no variation, returning zero array.")
            return np.zeros_like(img, dtype=np.uint8)

        img_scaled = (img_clipped - min_val) / denom * 255

        return np.array(img_scaled, dtype=np.uint8)
    
    def load_and_process(self, base_path, channel):
        path = f"{base_path}-ch{channel}sk1fk1fl1.tiff"
        img = imread(path)
        img = self.normalize(img)
        return self.transform(Image.fromarray(img))

    def __len__(self):
        return len(self.img_list)
    
    def __getitem__(self, idx):
        
        base_path = self.img_list[idx]
        
        if self.bf_channels == 1:
            bf_channels = [6, 6, 6, 6, 6]  # only use the main BF channel
        elif self.bf_channels == 3:
            bf_channels = [6, 7, 8]
        else:
            raise ValueError("Invalid number of BF channels. Must be 1 or 3.")
    
        if_channels = [1, 2, 3, 4, 5]

        # Bright field (BF) images
        bf_images = [self.load_and_process(base_path, ch) for ch in bf_channels]
        bf_tensor = torch.cat(bf_images)

        # Ground truth (GT) images (or Immunofluorescence (IF) images)
        gt_images = [self.load_and_process(base_path, ch) for ch in if_channels]
        gt_tensor = torch.cat(gt_images)

        result = {'gt': gt_tensor, 'bf': bf_tensor}

        if self.stage == 'test':
            result['filename'] = base_path

        return result
