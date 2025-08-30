import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

# ────────────────────────── first-stage autoencoder ────────────────────────── #
from src.model.ldm.models.autoencoder import VQModelTorch, AutoencoderKLTorch, IdentityFirstStage

# ─────────────────────────────── denoiser network ──────────────────────────── #
from src.model.swin_unet import UNetModel_Swin
from src.model.swin_unet_with_CrossAttn import UNetModel_Swin_CrossAtten

# ────────────────────────────  Noise Scheduler  ────────────────────────────── #
from src.model.noise_scheduler import Noise_Scheduler

from src.utils.visualization_utils import visualize_multi_channel_sample

from cellSAM import get_model, CellSAM
import numpy as np
from segment_anything.utils.transforms import ResizeLongestSide
from typing import List, Optional, Union, Tuple



class CellResDM(nn.Module):
    """
    A compact trainer/serving wrapper for CellResDM:
        * build()  – instantiate sub-modules from cfg
        * train_on_batch(data) – one optimizer/ema step
        * sample(lq, steps)    – progressive inference
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        #################
        # autoencoder
        #################
        if self.cfg.autoencoder is None:
            self.ae = IdentityFirstStage()
            ae_out_ch = self.cfg.model.unet_params.in_channels
        else:
            ae_cfg = self.cfg.autoencoder
            auto_encoder = {'vq': VQModelTorch,
                   'kl': AutoencoderKLTorch}[ae_cfg.type]
            self.ae = auto_encoder(**ae_cfg.params).eval()
            for p in self.ae.parameters(): p.requires_grad_(False)

            ckpt = torch.load(ae_cfg.autoencoder.ckpt_path, map_location='cpu')
            self.ae.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
            ae_out_ch = ae_cfg.params.embed_dim

        #######################
        # diffusion scheduler
        #######################
        self.scheduler = Noise_Scheduler(**self.cfg.diffusion.scheduler_params)

        ###################################
        # CellSAM conditioning if enabled
        ###################################
        if cfg.model.cellSAM_feature_conditioning:
            cellSAM = get_model(None)
            for p in cellSAM.parameters(): 
                p.requires_grad_(False)
            
            cellSAM.eval()
            self.cellSAM = cellSAM

            assert self.cfg.model.cellSAM_adapter is not None, \
                "CellSAM adapter must be specified in the configuration if using CellSAM feature conditioning."

            self.cell_feature_adapter = CellSAMAdapter(
                in_ch=self.cfg.model.cellSAM_adapter.hidden_size, 
                out_ch=self.cfg.model.cellSAM_adapter.out_channels,
                scale=self.cfg.model.cellSAM_adapter.scale,
            )

        ###################
        # denoiser
        ###################
        model_cfg = self.cfg.model
        model_cfg.unet_params.out_channels = ae_out_ch

        # add cellSAM feature dimension if enabled
        if self.cfg.model.cellSAM_feature_conditioning:
            model_cfg.unet_params.cellSAM_feature_dim = self.cfg.model.cellSAM_adapter.out_channels

        assert model_cfg.unet_params.conditioning_type in ["concat", "crossattn"], \
            f"Unsupported conditioning type: {model_cfg.unet_params.conditioning_type}. " \
            "Supported types are 'concat' and 'crossattn'."
            
        if model_cfg.unet_params.conditioning_type == "crossattn":
            assert self.cfg.model.unet_params.cond_bf_images, \
                "Cross-attention conditioning requires CellSAM feature conditioning to be enabled."
            
            # Also please note that, cross-attention conditioning is only for the raw bf images.
            # It is implemented for the CellSAM features which means CellSAM features are still concatenated
            # to the input of the denoiser network.
            
            # Use UNet with Cross-Attention
            self.denoiser = UNetModel_Swin_CrossAtten(**model_cfg.unet_params)
        else:
            self.denoiser = UNetModel_Swin(**model_cfg.unet_params)
    
    def forward(self, 
                bf_imgs, 
                if_imgs, 
                return_noise_input=True,
                return_time_dependent_mse_weight=False):
        """Training step for one batch""" 
        # Encode target
        # check whether bf_imgs and if_imgs are the same shape
        if bf_imgs.shape[1] != if_imgs.shape[1]:
            # if the number of channels is different, we repeat the bf_imgs in the channel dimension
            bf_imgs = bf_imgs.repeat(1, if_imgs.shape[1] // bf_imgs.shape[1], 1, 1)
        
        residual = bf_imgs - if_imgs  # Assuming bf_imgs is the low-quality input
        x_encoded = self.ae.encode(if_imgs)

        # Sample timesteps and noise
        t = torch.randint(0, self.cfg.diffusion.scheduler_params.num_timesteps, (x_encoded.size(0),), device=x_encoded.device)
        noise = torch.randn_like(x_encoded)
        x_noisy = self.scheduler.add_noise(x_encoded, residual, t, noise=noise)


        if self.cfg.model.unet_params.cond_bf_images:
            bf_imgs_encoded = self.ae.encode(bf_imgs)

            x_noisy = torch.cat([x_noisy, bf_imgs_encoded], dim=1)  # Concatenate along channel dimension


            if self.cfg.model.cellSAM_feature_conditioning:
                bf_imgs_cellsam = self.to_cellsam_rgb_gpu(bf_imgs, mode="bf", return_tensor=True) # A list of tensors
                # concat the list of tensors into a single tensor
                bf_imgs_cellsam = torch.stack(bf_imgs_cellsam, dim=0) # B*[3, 512, 512] -> [B, 3, 512, 512]

                with torch.no_grad():
                    feats, paddings = self.cellSAM.generate_embeddings(
                        images = bf_imgs_cellsam,
                        transform = False,
                        device = bf_imgs_cellsam.device,  # Use the same device as bf_imgs_cellsam
                    )

                feats = self.cell_feature_adapter(feats)  # [B, 32, 512, 512]
                x_noisy = torch.cat([x_noisy, feats], dim=1)  # Concatenate along channel dimension

        # Predict noise
        noise_pred = self.denoiser(x=x_noisy, timesteps=t) 

        if return_time_dependent_mse_weight:
            # Get the time-dependent MSE weight
            mse_weight = self.scheduler.get_mse_weights(t)

        if return_noise_input and return_time_dependent_mse_weight:
            return noise_pred, x_noisy, t, mse_weight
        elif return_noise_input:
            return noise_pred, x_noisy, t
        elif return_time_dependent_mse_weight:
            return noise_pred, mse_weight
        else:
            return noise_pred
        
    
    
    @torch.no_grad()
    def sample(self, 
               bf_imgs, 
               num_inference_steps=15, 
               strength=1.0,
               idle_device=None,
               save_all_results=False):
        """Progressive denoising sampling"""
        self.denoiser.eval()

        
        device = bf_imgs.device
        if bf_imgs.ndim == 3:
            # If bf_imgs is a single image, add batch dimension
            bf_imgs = bf_imgs.unsqueeze(0) # [1, C, H, W]


        if not (0 < strength <= 1.0):
            raise ValueError(f"Strength must be in (0, 1], but got {strength}")

        if idle_device is not None:
            to_idle = lambda x: x.to(idle_device)
        else:
            to_idle = lambda x: x

        if save_all_results:
            model_output_list = []  # Store all intermediate outputs for visualization
            denoised_latents_list = []  # Store all decoded latents for visualization
        
        ######################################################
        # Initialize the scheduler with inference parameters
        ######################################################
        self.scheduler.set_inference_timesteps(num_inference_steps)
        self.scheduler.set_strength(strength)

        #####################################################
        # Prepare the encoded bright field images and noise
        #####################################################
        bf_imgs_encoded = self.ae.encode(bf_imgs) 
        encoder_noise = torch.randn_like(bf_imgs_encoded, device=device)  # Generate noise for the encoder input

            
            # Here we do not do rescale to -1, 1 range, we assume model can handle the range of the input images
            # bf_imgs = self.rescale(bf_imgs, (0, 255), (-1, 1), clamp=True)  # Rescale to [-1, 1]
        
        # Initialize the latent input with noise
        latent_input = bf_imgs_encoded + self.scheduler.get_kappa() * encoder_noise  # Add noise to the encoded images

        if save_all_results:
            # Store the initial latent input for visualization
            denoised_latents_list.append(latent_input)

        ############################################
        # CellSAM feature extraction if enabled
        ############################################    

        if self.cfg.model.cellSAM_feature_conditioning:
            bf_imgs_cellsam = self.to_cellsam_rgb_gpu(bf_imgs, mode="bf", return_tensor=True) # A list of te
            # concat the list of tensors into a single tensor
            bf_imgs_cellsam = torch.stack(bf_imgs_cellsam, dim=0) # B*[3, 512, 512] -> [B, 3, 512, 512]

            with torch.no_grad():
                feats, paddings = self.cellSAM.generate_embeddings(
                    images = bf_imgs_cellsam,
                    transform = False,
                    device = bf_imgs_cellsam.device,  # Use the same device as bf_imgs_cellsam
                )

            feats = self.cell_feature_adapter(feats)  # [B, 32, 512, 512]

        
        ############################################
        # Denoising loop
        ############################################

        # timesteps = tqdm(self.scheduler.inference_timesteps, desc="Diffusion Steps")
        timesteps = self.scheduler.inference_timesteps  # Use the pre-defined inference timesteps
        
        for i, timestep in enumerate(timesteps):
            timestep = timestep.to(device)  # Ensure timestep is on the correct device
            if self.cfg.model.unet_params.cond_bf_images:
                # [B, C, H, W] -> [B, C + C_bf, H, W]
                model_input = torch.concat([latent_input, bf_imgs_encoded], dim=1)  # Concatenate noise to the bf_imgs

                if self.cfg.model.cellSAM_feature_conditioning:
                    # Concatenate the CellSAM features to the model input
                    model_input = torch.concat([model_input, feats], dim=1)

            else:
                # [B, C, H, W]
                model_input = encoder_noise

            model_output = self.denoiser(
                x=model_input, 
                timesteps=timestep 
            )

            latent_input = self.scheduler.step(
                time_step=timestep, 
                # latents=model_input, 
                latents=latent_input, # Here we use the latent input from the previous step, as we use conditional denoising
                model_output=model_output
            )

            if save_all_results:
                model_output_list.append(model_output)
                denoised_latents_list.append(latent_input)


        to_idle(self.denoiser)

        #################################################################
        # Decode the final latent representation to get the output image
        #################################################################

        result = self.ae.decode(latent_input)
        to_idle(self.ae)

        ##################################
        # Print final ranges for debugging
        ##################################

        if save_all_results:
            # decode all denoised latents for visualization
            denoised_images_list = [self.ae.decode(latent) for latent in denoised_latents_list]

            return {
                'result': result,
                'model_output_list': model_output_list,  # List of model outputs at each step
                'denoised_images_list': denoised_images_list[1:],  # List of decoded latents at each step, 0 is the initial noise
            }
        else:
            return result
    
    def rescale(x, old_range, new_range, clamp=False):
        """
        Rescale a tensor from old_range to new_range.
        old_range: tuple (min, max)
        new_range: tuple (min, max)
        """
        old_min, old_max = old_range
        new_min, new_max = new_range

        # Scale to [0, 1]
        x = (x - old_min) / (old_max - old_min)

        # Scale to [new_min, new_max]
        x = x * (new_max - new_min) + new_min

        if clamp:
            # Clamp the values to the new range
            x = torch.clamp(x, new_min, new_max)

        return x

    @torch.no_grad()
    def derect_forward_for_generation(self, 
               bf_imgs, 
               idle_device=None,):
        """Progressive denoising sampling"""
        self.denoiser.eval()

        
        device = bf_imgs.device
        if bf_imgs.ndim == 3:
            # If bf_imgs is a single image, add batch dimension
            bf_imgs = bf_imgs.unsqueeze(0) # [1, C, H, W]



        if idle_device is not None:
            to_idle = lambda x: x.to(idle_device)
        else:
            to_idle = lambda x: x


        #####################################################
        # Prepare the encoded bright field images and noise
        #####################################################
        bf_imgs_encoded = self.ae.encode(bf_imgs) 
        encoder_noise = torch.randn_like(bf_imgs_encoded, device=device)  # Generate noise for the encoder input

            
        # Here we do not do rescale to -1, 1 range, we assume model can handle the range of the input images
        # bf_imgs = self.rescale(bf_imgs, (0, 255), (-1, 1), clamp=True)  # Rescale to [-1, 1]
        
        # Initialize the latent input with noise
        latent_input = bf_imgs_encoded + self.scheduler.get_kappa() * encoder_noise  # Add noise to the encoded images


        ########################################
        # CellSAM feature extraction if enabled
        ########################################

        if self.cfg.model.cellSAM_feature_conditioning:
            bf_imgs_cellsam = self.to_cellsam_rgb_gpu(bf_imgs, mode="bf", return_tensor=True) # A list of tensors
            # concat the list of tensors into a single tensor
            bf_imgs_cellsam = torch.stack(bf_imgs_cellsam, dim=0) # B*[3, 512, 512] -> [B, 3, 512, 512]

            with torch.no_grad():
                feats, paddings = self.cellSAM.generate_embeddings(
                    images = bf_imgs_cellsam,
                    transform = False,
                    device = bf_imgs_cellsam.device,  # Use the same device as bf_imgs_cellsam
                )

            feats = self.cell_feature_adapter(feats)  # [B, 32, 512, 512]

        ############################################
        # Denoising loop
        ############################################

        if self.cfg.model.unet_params.cond_bf_images:
            # [B, C, H, W] -> [B, C + C_bf, H, W]
            model_input = torch.concat([latent_input, bf_imgs_encoded], dim=1)  # Concatenate noise to the bf_imgs

            if self.cfg.model.cellSAM_feature_conditioning:
                # Concatenate the CellSAM features to the model input
                model_input = torch.concat([model_input, feats], dim=1)
        else:
            # [B, C, H, W]
            model_input = encoder_noise

        model_output = self.denoiser(
            x=model_input, 
            timesteps=torch.tensor(14, device=device)  # Start with timestep T-1 (14 for 15 steps, 0-indexed)
        )

        to_idle(self.denoiser)

        #################################################################
        # Decode the final latent representation to get the output image
        #################################################################

        result = self.ae.decode(model_output)
        to_idle(self.ae)

        return result

    
    def to_cellsam_rgb_gpu(
        self,
        tensor: torch.Tensor,                        # (B,5,H,W)，float 0–1
        mode: str,                                   # "bf" | "if"
        pattern: str = "gray",                       # if mode="if": "gray" | "bf_if_bf"
        bf_single: Optional[torch.Tensor] = None,    # (B,1,H,W) for pattern="bf_if_bf"
        target_size: int = 512,
        percentile_clip: Optional[Tuple[int, int]] = None,  # e.g. (1,99)
        return_tensor: bool = False                  # True->List[Tensor 3×H×W], False->List[np.uint8 H×W×3]
    ) -> Union[List[torch.Tensor], List[np.ndarray]]:
        """ Convert a tensor to RGB images for CellSAM processing."""

        assert mode in ("bf", "if"), f"Unknown mode {mode}"
        B, C, H, W = tensor.shape
        assert C == 5, "Expect 5 channels"
        
        device = tensor.device
        t = tensor  # (B,5,H,W) on GPU

        # 1) Build RGB images from tensor
        rgb_list: List[torch.Tensor] = []
        for b in range(B):
            tb = t[b]  # (5,H,W)
            if mode == "bf":
                gray = tb[0:1]                           # (1,H,W)
                rgb = gray.repeat(3,1,1)                 # (3,H,W)
                rgb_list.append(rgb)
            elif  mode == "if":
                if pattern == "gray":
                    for c in range(5):
                        gray = tb[c:c+1]
                        rgb = gray.repeat(3,1,1)
                        rgb_list.append(rgb)
                elif pattern == "bf_if_bf":
                    assert bf_single is not None, "Need bf_single for bf_if_bf"
                    bf = bf_single[b:b+1].to(device)   # (1,H,W)
                    for c in range(5):
                        if_ch = tb[c:c+1]
                        rgb = torch.cat([bf, if_ch, bf], dim=0)  # (3,H,W)
                        rgb_list.append(rgb)
                else:
                    raise ValueError(f"Unknown pattern {pattern}")
            else:
                raise ValueError(f"Unknown mode {mode}")

        # 2) stack and resize
        imgs = torch.stack(rgb_list, dim=0)  # (N,3,H,W)
        imgs = F.interpolate(imgs, size=(target_size, target_size),
                            mode="bilinear", align_corners=False)  # (N,3,Ts,Ts)

        if percentile_clip is not None:
            lo, hi = percentile_clip
            # percentile clip
            for i in range(imgs.shape[0]):
                img = imgs[i]  # (3,Ts,Ts)
                low_val = torch.quantile(img, lo/100.0)
                high_val = torch.quantile(img, hi/100.0)
                img = (img - low_val) / (high_val - low_val + 1e-6)
                imgs[i] = img.clamp(0.0, 1.0)
        else:
            # normalize to 0-1 with clamp
            imgs = (imgs - imgs.min()) / (imgs.max() - imgs.min() + 1e-6)
            imgs = imgs.clamp(0.0, 1.0)


        if return_tensor:
            # GPU，float 0–1 tensor
            return [imgs[i] for i in range(imgs.shape[0])] # eacg is torch.Tensor 3×H×W 0-1
        else:
            # CPU，uint8，H×W×3 numpy
            out_np = []
            for i in range(imgs.shape[0]):
                im = (imgs[i].permute(1,2,0) * 255.0).round().clamp(0,255).to(torch.uint8)
                out_np.append(im.cpu().numpy())
            return out_np
        
    @torch.no_grad()
    def extract_if_features(
        self,
        if_tensor: torch.Tensor, # (B, 5, H, W)
    ):
        """ 
            Extract CellSAM features from the input tensor.
            if_tensor: (B, 5, H, W) tensor with 5 channels
        """
        device = if_tensor.device
        B, C, H, W = if_tensor.shape          # C = 5
        if_imgs_cellsam = self.to_cellsam_rgb_gpu(if_tensor, mode="if", return_tensor=True) # B*5 * [3, H, W] tensors

        # if_imgs_cellsam is a list of tensors, each tensor is (3, H, W), 5 ch of B1, 5 ch of B2, ...
        # if_imgs_cellsam = torch.stack(if_imgs_cellsam, dim=0)  # (B*5, 3, H, W)

        per_ch_feats = []
        for i in range(C):
            # concat the processed images of each channel
            if_imgs_per_channel_list = [if_imgs_cellsam[i+j*5] for j in range(B)]
            if_imgs_per_channel = torch.stack(if_imgs_per_channel_list, dim=0)  # (B, 3, H, W)


            feats, _ = self.cellSAM.generate_embeddings(
                # images = if_imgs_cellsam,
                images = if_imgs_per_channel,
                transform = False,
                device = device,  # Use the same device as if_imgs_cellsam
            )

            per_ch_feats.append(feats)  # feats is (B, 256, 16, 16)
        
        # Concatenate the features along the batch dimension
        feats = torch.cat(per_ch_feats, dim=0)  # (B*5, 256, 16, 16)

        # feats is (B*5, 256, 64, 64)
        # Reshape feats to (B, 5, 256, 64, 64)
        feats = feats.view(B, 5, *feats.shape[1:])

        return feats


class CellSAMAdapter(nn.Module):
    """
        64*64*256  ->  512*512*C_out
        Conv1*1 to reduce the channels  ->  bilinear upsample  ->  GN+SiLU
    """
    def __init__(self, in_ch=256, out_ch=32, scale=8, use_norm=True):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, 1)
        if use_norm:
            groups = 1 if out_ch < 8 else min(8, out_ch)
            self.norm = nn.GroupNorm(groups, out_ch)
        else:
            self.norm = nn.Identity()
        self.act  = nn.SiLU()
        self.up   = nn.Upsample(scale_factor=scale,
                                mode='bilinear', align_corners=False)

    def forward(self, x):                       # (B,256,64,64)
        x = self.reduce(x)                      # (B,32,64,64)
        x = self.up(x)                          # (B,32,512,512)
        return self.act(self.norm(x))