# Data Intensive Science Final Project: Transforming Drug Discovery with Generative AI and Foundation Models: Enhancing High-Throughput Screening

This is the official implementation for DIS final project: **Transforming Drug Discovery with Generative AI and Foundation Models: Enhancing High-Throughput Screening**.
This project aims to develop an image-to-image generative models for synthetic
image generation in biomedical contexts. 

## Environment Setup
To create the environment with conda, run the following commands in the terminal:

```bash
conda create -n CellResDM python=3.9
conda activate CellResDM
pip install -r requirements.txt
```

Otherwise, you can also do this with Python vitual environment:
```bash
python3.9 -m venv CellResDM
source CellResDM/bin/activate
pip install -r requirements.txt
```

(Optional) To use this conda environment in Jupyter Notebook, run the following command in the terminal:

```bash
pip install ipykernel
python -m ipykernel install --user --name CellResDM --display-name "Python (CellResDM)"
```

## Data Preparation

We use the Cell Painting Gallery dataset. To prepare the data for training and evaluation, follow these steps:

### 1. Install AWS CLI

The dataset is hosted on an AWS S3 bucket. Please install the AWS CLI first.  
Detailed instructions can be found in the [Amazon AWS Documentation](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html).

### 2. Download the Dataset

We provide a shell script to automatically download both the raw images and the illumination correction files:

```bash
bash scripts/download_cpg_images_and_illum.sh
```

The downloaded files will be stored under:

```bash
<Your_Data_Path>/
└── cpg0000-jump-pilot_source4/
    ├── illum/
    │   ├── BR00116991/
    │   ├── BR00116992/
    │   ├── ...
    └── images/
        ├── BR00116991__2020-11-05T19_51_35-Measurement1/
        ├── BR00116992__2020-11-05T21_31_31-Measurement1/
        ├── ...

```

Each  `images/` subfolder contains raw Cell Painting images for a specific plate and acquisition date.

> ⚠️ **Important**  
> The script uses the current working directory as the destination. Make sure to `cd` into your preferred location before running it.  
>  
> The total size of the downloaded dataset exceeds **600 GB**. Please ensure you have **at least 700 GB** of free disk space before starting the download.


## Training

### Preparations
Before starting training, please make the following preparations:

1. **Set the dataset path**  
   Open `configs/main.yaml` and set the value of `data_dir` to the full path of your downloaded `images/` folder, for example:

   ```yaml
   data_dir: /path/to/your/data/cpg0000-jump-pilot_source4/images
   ```

2. **Configure Weights & Biases (wandb)**
- Make sure you're logged in to your [wandb](https://wandb.ai/) account and have configured your project.
- Alternatively, if you do not wish to use wandb, you can disable it by setting the following in your configuration or CLI:

  ```yaml
  wandb:
    mode: disabled
    ```
3. **Hardware requirement**  
    The training script assumes you have at least two GPUs, each with ≥80 GB memory (e.g., A100 or similar).
    If not, consider:
    - Launching with a single GPU via `python -m src.main`
   - Reducing `batch_size` or resolution to fit within GPU limits


### Training Scripts
Below are the commands to launch various training experiments. All commands assume you have already set up your environment, configured `configs/main.yaml`, and are in the project root.

---

#### 1. Train CellResDM

```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000
```

#### 2. Train DeepHCS Baseline
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main_unet_baseline \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    model.type=DeepHCS \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000
```

#### 3. Train Pix2Pix Baseline
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main_p2p_gan_baseline \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    model.type=Pix2Pix \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000
```

#### 4. Train CellResDM without LPIPS loss
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.lpips_weight=0 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000
```

#### 5. Train CellResDM with time-dependent MSE weights
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.use_time_mse_weight=True \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000
```

#### 6. Train CellResDM with 3-channel BF conditioning
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=100 \
    checkpointing.ckpt_save_interval=10000 \
    dataset.bf_channels=3 \
    model.unet_params.in_channels=15
```

#### 7. Train CellResDM with cross-attention conditioning
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000 \
    model.unet_params.conditioning_type="crossattn"
```

#### 8. Train CellResDM with CellSAM Feature Conditioning

```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000 \
    model.cellSAM_feature_conditioning=True \
```

<!-- > **Note**:
> - If you do not specify `model.cellSAM_adapter.out_channels`, it defaults to 32.
> - To combine CellSAM feature conditioning with the cross-attention conditioning from experiment 7, add:
> ```bash model.unet_params.conditioning_type="crossattn ``` -->

> **Note:**  
> - If you do not specify `model.cellSAM_adapter.out_channels`, it defaults to `32`.  
> - To combine CellSAM feature conditioning with the cross-attention conditioning from experiment 7, set `model.unet_params.conditioning_type="crossattn"`.

#### 9. Train CellResDM with CellSAM Conditioning & Alignment Loss
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000 \
    model.cellSAM_feature_conditioning=True \
    model.cellSAM_adapter.out_channels=5 \
    model.cellSAM_feature_alignment_loss_weight=1.0
```

#### 10. Train CellResDiT-XL/8
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000 \
    model.type=CellResDiT \
    training.num_steps=100001 \
    model.dit_cellres.depth=28 \
    model.dit_cellres.hidden_size=1152 \
    model.dit_cellres.patch_size=8 \
    model.dit_cellres.num_heads=16
```

> **Note:**
> - To train CellResDiT-XL/4, set `model.dit_cellres.patch_size=4`.

#### 11. Train CellResDiT-XL/8 with REPA Alignment Loss
```bash
torchrun --standalone --nproc_per_node=2 --master_port=9989 \
    -m src.main \
    --config-name main.yaml \
    ddp.launcher=pytorch \
    data_loader.train.batch_size=2 \
    training.vis_training_interval=2000 \
    checkpointing.ckpt_save_interval=10000 \
    model.type=CellResDiT \
    training.num_steps=100001 \
    model.dit_cellres.depth=28 \
    model.dit_cellres.hidden_size=1152 \
    model.dit_cellres.patch_size=8 \
    model.dit_cellres.num_heads=16 \
    model.dit_cellres.repa_cellsam=True \
    model.dit_cellres.repa_alignment_layer=8 \
    training.dit_cellres.cellSAM_repa_loss_weight=1.0 \
    training.dit_cellres.repa_loss_mode="dot"
```

> **Tip:**  
> You can also refer to the `scripts/train_CellResDM.sh` script, which contains the launch commands for most of the experiments listed above.


## Evaluation
To evaluate your trained model, run:

```bash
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
    data_loader.test.batch_size=16
```

### Notes:  
- **Checkpoint Path**  
Checkpoints are saved under
`checkpoint_dir/YYYY-MM-DD/HH-MM-SS/checkpoint_{STEP}.pth`.
If you haven’t modified checkpoint_dir, set eval.ckpt_tag to the corresponding
`YYYY-MM-DD/HH-MM-SS/checkpoint_{STEP}`.
- **Customizing Parameters**  
Adjust your `model.*` and `training.*` parameters as needed for each experiment.
- **Visualization Settings**
  - `eval.num_vis`: Number of denoising–process visualizations to generate.
  - `eval.max_num_samples`: Maximum number of samples to process in this run.
  - `eval.pure_vis_num_cellprofiler`: Number of images to save for CellProfiler analysis.  
    Only the first image of each batch is saved until this limit is reached.  
    For example, with `eval.pure_vis_num_cellprofiler=500` and `data_loader.test.batch_size=16`,  
    you will get `500 // 16 = 31` images.

> **Tip:**
> You can also refer to the `scripts/eval_CellResDM.sh` script, which includes most of the evaluation commands.

## CellProfiler Pipeline

The `cellprofiler_pipeline/` folder contains our CellProfiler feature-extraction pipeline (`.cppipe`). Follow the steps below to run it:

1. **Install CellProfiler**  
   - Download and install the latest version of CellProfiler on a GUI-enabled machine (Windows or macOS):  
     https://cellprofiler.org/releases  

2. **Open the Pipeline**  
   - Launch CellProfiler and open the `.cppipe` file in the `cellprofiler_pipeline/` directory.  

3. **Configure Metadata & Names**  
   - In the **Metadata** module, update the file patterns and metadata rules to match your dataset layout.  
   - In the **NamesAndTypes** module, verify that the correct channels and file extensions are assigned.  

4. **Run the Pipeline**  
   - Click **Analyze Images** to execute the pipeline on your data.  

5. **Inspect Outputs**  
   - After the run completes, you will find one or more CSV files containing measurements for:  
     - **Compartments**: Cells, Nuclei, Cytoplasm  
     - **Feature classes** (10 in total): e.g., Intensity, Texture, Granularity, Radial Distribution, Neighbors, (etc.)  
     - Each measurement includes **mean** and **standard deviation** per object.  

6. **Downstream Analysis**  
   - Load the CSV(s) into your analysis environment (e.g., Python/pandas)  
   - Extract the seven main feature classes across the three compartments  
   - Compute correlation

## Acknowledgement

For reproducibility, all core components in this project were built from scratch. We primarily referred to:

- [CellResDM official repository](https://github.com/XiaodanXing/CellResDM)  
- [Latent Diffusion Model (LDM) implementation](https://github.com/CompVis/latent-diffusion)  
- [Huggingface Diffusers](https://huggingface.co/docs/diffusers/en/index)  

For the extension experiments, we integrated and adapted implementations from:

- [cellSAM](https://github.com/vanvalenlab/cellSAM)  
- [DiT](https://github.com/facebookresearch/DiT)  
- [REPA](https://github.com/sihyun-yu/REPA)  

We gratefully acknowledge these excellent open-source projects.  

## Usage Declaration

This repository is intended for academic research purposes only and not for commercial use.  

## License

This repository is licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).  
© 2025 Xiaoye Wang. See [LICENSE](./LICENSE) for details.

This means you are free to use, modify, and distribute the code for **non-commercial academic and research purposes**, with proper attribution.

For commercial use, please contact the author.

## Declaration of Using Generative AI Tools

During the development of this coursework, generative AI tools (such as ChatGPT and Claude) were used to assist with debugging and to improve the clarity of the code and aesthetics of plotting. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the final submission.