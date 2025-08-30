import torch
import torch.nn as nn
from src.model.dit import DiT, FinalLayer      

def build_mlp(hidden_size, projector_dim, z_dim):
    """
        From https://github.com/sihyun-yu/REPA, 
        for building MLP projector for feature alignment.
    """
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

class DiT_BF2IF(DiT):
    """
    DiT customised for CellResDM:
    * no class labels
    * input = noisy IF latent + BF latent
    * output = IF latent
    """
    def __init__(
        self,
        latent_channels: int = 5, # IF latent channels
        cond_bf: bool = True, # whether to condition on BF latent
        bf_channels: int = 5, # BF latent channels
        hidden_size: int = 1024, # hidden size of the transformer
        repa_cellsam: bool = False, # whether to use REPA-CellSAM
        projector_dim: int = 2048, # dimension of the projector for REPA-CellSAM
        cell_feature_dim: int = 256, # dimension of the cell feature for REPA-CellSAM
        repa_alignment_layer: int = 0, # alignment layer for REPA-CellSAM, set to 0 for no alignment
        **kwargs,
    ):  
        """
        Args:
            latent_channels (int): Number of channels in the IF latent.
            cond_bf (bool): Whether to condition on BF latent.
            bf_channels (int): Number of channels in the BF latent.
            hidden_size (int): Hidden size of the transformer.
            repa_cellsam (bool): Whether to use REPA-CellSAM.
            projector_dim (int): Dimension of the projector for REPA-CellSAM.
            cell_feature_dim (int): Dimension of the cell feature for REPA-CellSAM.
            repa_alignment_layer (int): Alignment layer for REPA-CellSAM, set to 0 for no alignment.
            **kwargs: Additional keyword arguments for the DiT base class.
        """

        if cond_bf:
            assert bf_channels > 0, "BF channels must be positive when conditioning on BF latent."
        else:
            assert bf_channels == 0, "BF channels must be zero when not conditioning on BF latent."
        
        in_ch = latent_channels + bf_channels
        kwargs.update(dict(in_channels=in_ch))
        super().__init__(**kwargs)         # build base DiT

        # Delete the original class embedding
        self.y_embedder = None

        # reset and input embedder and final layer
        self.latent_channels = latent_channels
        self.out_channels = latent_channels * (2 if self.learn_sigma else 1)
        self.final_layer = FinalLayer(self.blocks[0].norm1.normalized_shape[0],
                                      self.patch_size, self.out_channels)
        
        if repa_cellsam:
            self.projector = build_mlp(
                hidden_size=hidden_size, projector_dim=projector_dim,
                z_dim=cell_feature_dim,
            )

            # initialize the projector
            for m in self.projector.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            self.repa_alignment_layer = repa_alignment_layer
    # ----------------------------------------------------------

    def forward(self, x, timesteps):
        """
        x : (B, latent+bf, H, W)
        timesteps : (B,)
        """
        # patchify & pos-embed
        t = timesteps
        x = self.x_embedder(x) + self.pos_embed
        N,T,D = x.shape

        # only timestep conditioning     
        c = self.t_embedder(t)

        # # transformer blocks
        # for blk in self.blocks:
        #     x = blk(x, c)

        z_mid = None
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x, c)
            if hasattr(self, "projector") and i == self.repa_alignment_layer:
                z_mid = x      

        # project back to image/latent grid
        x = self.final_layer(x, c)
        x = self.unpatchify(x)             # (B, out_ch, H, W)

        if z_mid is not None:
            z_tilde = self.projector(z_mid.reshape(-1, D)).reshape(N, T, -1)   # (B,T,256)
            self._cached_feat = z_tilde         
            
        else:
            self._cached_feat = None
        return x
    
    def get_cached_feat(self, clear=True):
        z = getattr(self, "_cached_feat", None)
        if z is None:
            raise RuntimeError("forward() must be called before get_cached_feat()")
        if clear:
            self._cached_feat = None # clear cache
        return z

    

if __name__ == "__main__":
    # Example usage
    model = DiT_BF2IF(
        latent_channels=5,  # IF latent channels
        cond_bf=True,       # Condition on BF latent
        bf_channels=5,      # BF latent channels
        input_size=512,
        patch_size=4,
        depth=24,
        hidden_size=1024,
        num_heads=16,
        learn_sigma=False,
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
    print("DiT-CellResDM FLOPs:%s   MACs:%s   Params:%s \n" %(flops, macs, params))

    # For XL-8, FLOPs:2.4835 TFLOPS   MACs:1.2411 TMACs   Params:457.75 M 
    # For XL-4, FLOPs:9.9089 TFLOPS   MACs:4.952 TMACs   Params:457.012 M 