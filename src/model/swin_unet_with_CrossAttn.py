import os
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Sequence
import copy

from src.model.time_step_components import Timesteps, TimestepEmbedding

###################################################
# Use Swin Transformer layers with Cross-Attention
####################################################

from src.model.swin_layers import BasicLayer, normalization
from src.model.swin_layers_with_CrossAttn import BasicLayerCross
from src.model.unet_blocks import Upsample, Downsample, ResBlock2D

class UNetModel_Swin_CrossAtten(nn.Module):
    """
    A 2D UNet with Swin-style attention blocks and timestep embedding.

    This version includes cross-attention layers for class conditioning, which is not included in the original CellResDM.
    """
    def __init__(
        self,
        ##################
        # Sample configs
        ##################
        sample_size: Optional[Union[int, Tuple[int, int]]] = None,
        in_channels: int = 3,
        out_channels: int = 3,
        #########################
        # Time embedding configs
        #########################
        time_embedding_type: str = "positional",
        time_embedding_dim: Optional[int] = None,
        freq_shift: int = 0,
        flip_sin_to_cos: bool = True,
        num_train_timesteps: Optional[int] = None,
        #########################
        # UNet configs
        #########################
        # In CellResDM, they use channel_mult * base_channels as the output channels, we directly use block_out_channels
        # channel_mult: Optional[Union[Tuple[int, ...], Sequence[int]]]= (1, 2, 4, 8), 
        block_out_channels: Tuple[int, ...] = (160, 320, 640, 1280),
        layers_per_block: Union[int, Sequence[int]] = 2,
        downsample_padding: int = 1,
        dropout: float = 0.0,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
        use_scale_shift_norm: bool = True,
        cond_bf_images: bool = False,
        #########################
        # Swin Transformer configs
        #########################
        add_attention: bool = True,
        attention_head_dim: Optional[int] = 8,
        swin_depth: int = 2,
        swin_embed_dim: int = 192,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        patch_norm: bool = False,
        #########################
        # Class conditioning
        #########################
        class_embed_type: Optional[str] = None,
        num_class_embeds: Optional[int] = None,
        cellSAM_feature_conditioning: bool = False,
        cellSAM_feature_dim: Optional[int] = 0,
        #########################
        # Other configs
        #########################
        **kwargs
    ):
        super().__init__()
        # Broadcast layers_per_block to list
        num_down = len(block_out_channels)
        if isinstance(layers_per_block, int):
            layers_per_block = [layers_per_block] * num_down
        else:
            assert len(layers_per_block) == num_down, \
                f"layers_per_block must be int or list of length {num_down}"

        # Input conv
        self.in_channels = in_channels
        self.cond_bf_images = cond_bf_images
        if cond_bf_images:
            ##########################################################
            # Here we give bf conds a separate input conv layer, 
            # as we want to do cross-attention on the bf features
            ##########################################################
            self.bf_inchannels = in_channels
            self.conv_in_cond = nn.Conv2d(self.bf_inchannels, block_out_channels[0], kernel_size=3, padding=1)

        self.cellSAM_feature_conditioning = cellSAM_feature_conditioning
        if cellSAM_feature_conditioning:
            assert cellSAM_feature_dim > 0, "cellSAM_feature_dim must be specified when using cellSAM feature conditioning."
            in_channels += cellSAM_feature_dim
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)

        # Time embedding
        time_embed_dim = time_embedding_dim or block_out_channels[0] * 4
        if time_embedding_type == "positional":
            self.time_proj = Timesteps(block_out_channels[0], flip_sin_to_cos, freq_shift)
            t_dim = block_out_channels[0]
        else:
            self.time_proj = nn.Embedding(num_train_timesteps, block_out_channels[0])
            t_dim = block_out_channels[0]
        self.time_embedding = TimestepEmbedding(t_dim, time_embed_dim)

        # Class conditioning
        if class_embed_type is None and num_class_embeds:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)
        elif class_embed_type == "timestep":
            self.class_embedding = TimestepEmbedding(t_dim, time_embed_dim)
        elif class_embed_type == "identity":
            self.class_embedding = nn.Identity()
        else:
            self.class_embedding = None

        # Build down blocks
        self.down_blocks = nn.ModuleList()
        in_ch = block_out_channels[0]
        for i, out_ch in enumerate(block_out_channels):
            for j in range(layers_per_block[i]):
                block = ResBlock2D(
                    in_channels=in_ch,
                    emb_channels=time_embed_dim,
                    dropout=dropout,
                    out_channels=out_ch,
                    use_scale_shift_norm=use_scale_shift_norm,
                    up=False,
                    down=False,
                )
                self.down_blocks.append(block)
                in_ch = out_ch
            # Add Swin Transformer after first block of each level if desired
            if add_attention:
                swin = BasicLayerCross(
                    in_chans=in_ch,
                    embed_dim=swin_embed_dim,
                    num_heads=swin_embed_dim // attention_head_dim,
                    window_size=window_size,
                    depth=swin_depth,
                    img_size=sample_size if isinstance(sample_size, int) else sample_size[0] >> i,
                    patch_size=1,
                    mlp_ratio=mlp_ratio,
                    norm_layer=normalization,
                    patch_norm= patch_norm,
                    qkv_bias=True,
                    qk_scale=None,
                    use_checkpoint=False,
                    drop=dropout,
                    attn_drop=0.,
                    drop_path=0.,
                )
                self.down_blocks.append(swin)
            # Downsample between levels
            if i < num_down - 1:
                # self.down_blocks.append(
                #     nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=downsample_padding)
                # )
                self.down_blocks.append(
                    Downsample(in_ch, use_conv=True) # Use Downsample layer for learned downsampling
                )

            ##########################################
            # Specially added for cross-attention conditioning
            ############################################
            if i == num_down - 1:            # Final Level
                self.down_blocks_no_attn_only = [
                    blk for blk in self.down_blocks if isinstance(blk, (ResBlock2D, Downsample))
                ]

        self.down_blocks_cond = nn.ModuleList(
            [copy.deepcopy(m) for m in self.down_blocks_no_attn_only]
        )


        # Middle block
        self.mid_block = nn.Sequential(
            ResBlock2D(in_ch, time_embed_dim, dropout, out_channels=in_ch, use_scale_shift_norm=use_scale_shift_norm),
            BasicLayer(
                    in_chans=in_ch,
                    embed_dim=swin_embed_dim,
                    num_heads=swin_embed_dim // attention_head_dim,
                    window_size=window_size,
                    depth=swin_depth,
                    img_size=sample_size if isinstance(sample_size, int) else sample_size[0] >> i,
                    patch_size=1,
                    mlp_ratio=mlp_ratio,
                    norm_layer=normalization,
                    patch_norm= patch_norm,
                    qkv_bias=True,
                    qk_scale=None,
                    use_checkpoint=False,
                    drop=dropout,
                    attn_drop=0.,
                    drop_path=0.,
                ),
            ResBlock2D(in_ch, time_embed_dim, dropout, out_channels=in_ch, use_scale_shift_norm=use_scale_shift_norm),
        )

        # Build up blocks
        self.up_blocks = nn.ModuleList()
        for i, out_ch in enumerate(reversed(block_out_channels)):
            for j in range(layers_per_block[::-1][i]):
                block = ResBlock2D(
                    in_channels=in_ch + out_ch,
                    emb_channels=time_embed_dim,
                    dropout=dropout,
                    out_channels=out_ch,
                    use_scale_shift_norm=use_scale_shift_norm,
                    up=False,
                    down=False,
                )
                self.up_blocks.append(block)
                in_ch = out_ch
            if add_attention:
                swin = BasicLayer(
                    in_chans=in_ch,
                    embed_dim=swin_embed_dim,
                    num_heads=swin_embed_dim // attention_head_dim,
                    window_size=window_size,
                    depth=swin_depth,
                    img_size=sample_size if isinstance(sample_size, int) else sample_size[0] >> i,
                    patch_size=1,
                    mlp_ratio=mlp_ratio,
                    norm_layer=normalization,
                    patch_norm= patch_norm,
                    qkv_bias=True,
                    qk_scale=None,
                    use_checkpoint=False,
                    drop=dropout,
                    attn_drop=0.,
                    drop_path=0.,
                )
                self.up_blocks.append(swin)
            # Upsample except at last
            if i < num_down - 1:
                # self.up_blocks.append(
                #     nn.Upsample(scale_factor=2, mode='nearest')
                # )
                self.up_blocks.append(
                    Upsample(in_ch, use_conv=True)  # Use Upsample layer for learned upsampling
                )


        # Final normalization and output
        self.conv_norm_out = nn.GroupNorm(num_groups=norm_num_groups, num_channels=block_out_channels[0], eps=norm_eps)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, kernel_size=3, padding=1)

    def forward(self, 
                x: torch.Tensor, 
                timesteps: torch.Tensor, 
                class_labels: Optional[torch.Tensor] = None,
                cellSAM_features: Optional[torch.Tensor] = None,
                ):
        # Center input
        # Assume input in [0,1]
        # x = 2 * x - 1.0

        # Time embed
        t = timesteps
        if not torch.is_tensor(t):
            t = torch.tensor([t], device=x.device)
        t = t * torch.ones(x.shape[0], dtype=t.dtype, device=t.device)
        
        t_proj = self.time_proj(t).to(x.dtype)
        emb = self.time_embedding(t_proj)
        if self.class_embedding:
            c_emb = self.class_embedding(class_labels).to(x.dtype)
            emb = emb + c_emb
            
        # Extract conditional bf images
        if self.cond_bf_images:
            in_channels = self.bf_inchannels
            # The expected input shape is [B, in_channels (latent) + in_channels (BF) + cellSAM_feature_dim, H, W]
            x_src =  x[:, :in_channels, :, :]  # Extract bf images from input
            cond_bf_images = x[:, in_channels:2*in_channels, :, :]  # Extract bf images from input
            if self.cellSAM_feature_conditioning:
                cellSAM_features = x[:, 2*self.in_channels:, :, :]  # Extract cellSAM features if present
                x_src = torch.cat([x_src, cellSAM_features], dim=1)  # Concatenate cellSAM features to the input
            
        # Down path
        h_src  = self.conv_in(x_src)
        h_cond = self.conv_in_cond(cond_bf_images)
        
        skips = []
        idx_cond = 0
        
        # Down path

        ######################################
        # In down path, we use cross-attention layers for bf images conditioning.
        ######################################
        for blk in self.down_blocks:
            if isinstance(blk, (ResBlock2D, Downsample)):
                h_src  = blk(h_src , emb) if hasattr(blk,'emb_proj') else blk(h_src )
                h_cond = self.down_blocks_cond[idx_cond](h_cond, emb) \
                        if hasattr(self.down_blocks_cond[idx_cond],'emb_proj') \
                        else self.down_blocks_cond[idx_cond](h_cond)
                idx_cond += 1

                # Only for ResBlock2D, we save the skip connection
                if isinstance(blk, ResBlock2D):
                    skips.append(h_src)

            elif isinstance(blk, BasicLayerCross): 
                h_src = blk(h_src, h_cond)          
            else:                                  
                h_src = blk(h_src)
        
        # Middle
        for layer in self.mid_block:
            h_src = layer(h_src, emb) if hasattr(layer, 'emb_proj') else layer(h_src)

        # Up path
        for layer in self.up_blocks:
            if isinstance(layer, (ResBlock2D, BasicLayer)):
                # Pop skip for ResBlock2D
                if isinstance(layer, ResBlock2D):
                    skip = skips.pop()
                    h_src = torch.cat([h_src, skip], dim=1)
                h_src = layer(h_src, emb) if hasattr(layer, 'emb_proj') else layer(h_src)
            else:
                h_src = layer(h_src)

        # Final
        h_src = self.conv_norm_out(h_src)
        h_src = self.conv_act(h_src)
        return self.conv_out(h_src)

if __name__ == "__main__":
    # Example usage
    model = UNetModel_Swin_CrossAtten(
        sample_size=512,
        in_channels=5,
        out_channels=5,
        time_embedding_type="positional",
        time_embedding_dim=640,
        freq_shift=0,
        flip_sin_to_cos=True,
        cond_bf_images=True,
        block_out_channels=(160, 320, 640, 480),
        layers_per_block=2,
        dropout=0,
        attention_head_dim=32,
        norm_num_groups=32,
        norm_eps=1e-5,
        use_scale_shift_norm=True,
        add_attention=True,
        class_embed_type=None,
        num_class_embeds=None,
        swin_depth=2,
        swin_embed_dim=192,
        window_size=8,
        mlp_ratio=4,
        patch_norm=False,
    )

    print(model)

    B, C, H, W = 1, 10, 512, 512

    x  = torch.randn(B, C, H, W)
    t  = torch.randint(0, 15, (B,))   


    from calflops import calculate_flops
    flops, macs, params = calculate_flops(model=model, 
                                      args=[x, t],
                                      output_as_string=True,
                                      output_precision=4)
    print("UNet-Swin FLOPs:%s   MACs:%s   Params:%s \n" %(flops, macs, params))