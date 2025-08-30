import torch
import torch.nn as nn
import copy
from collections import OrderedDict
from src.model.conv_unet_baseline import UNetModel_Conv  
from src.model.deephcs import DeepHCS  
from src.model.pix2pix_net_blocks import define_G  

class ModelEMA:
    """Exponential Moving Average without deepcopy."""
    def __init__(self, model, model_cfg, decay=0.9999, device="cpu"):
        self.decay = decay
        self.device = torch.device(device)

        # ---- Re-instantiate the model ----
        if model_cfg.model.type.lower() == 'cellresdm':
            from src.model.cellres_diffusion import CellResDM 
            self.ema = CellResDM(model_cfg).to(self.device).eval()
        elif model_cfg.model.type.lower() == 'cellresdit':
            from src.model.cellres_dit import CellResDiT
            self.ema = CellResDiT(model_cfg).to(self.device).eval()
        else:
            raise ValueError(f"Unsupported model type for EMA: {model_cfg.model.type}")

        # ---- Update initial weights ----
        self.ema.load_state_dict(model.state_dict(), strict=True)

        # ---- Freeze EMA weights ----
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()        # Current model state_dict
        for k, v in self.ema.state_dict().items():
            v.copy_(v * d + msd[k].detach() * (1. - d))

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state_dict):
        self.ema.load_state_dict(state_dict)

class ModelEMA_UNetBaseline:
    """EMA for the pure Conv-UNet baseline."""
    def __init__(self, model: nn.Module, unet_cfg: dict, name: int='unet_baseline',
                 decay=0.9999, device="cpu"):
        self.decay  = decay
        self.device = torch.device(device)

        # Re-instantiate the UNet model based on the name
        if name == 'unet_baseline':
            self.ema = UNetModel_Conv(**unet_cfg).to(self.device).eval()
        elif name == 'deephcs':
            self.ema = DeepHCS(**unet_cfg).to(self.device).eval()
        else:
            raise ValueError(f"Unsupported model name for EMA: {name}")
        
        # Initialize EMA weights with the current model's state_dict
        self.ema.load_state_dict(model.state_dict(), strict=True)

        # Freeze EMA parameters
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay

        for (name, ema_p), (_, p) in zip(self.ema.named_parameters(),
                                         model.named_parameters()):
            ema_p.data.mul_(d).add_(p.data, alpha=1. - d)

        for (name, ema_b), (_, b) in zip(self.ema.named_buffers(),
                                         model.named_buffers()):
            ema_b.data.copy_(ema_b.data * d + b.data * (1. - d))

    # ------- checkpoint helpers ------- #
    def state_dict(self) -> OrderedDict:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        self.ema.load_state_dict(state_dict, strict=strict)

class ModelEMA_Pix2Pix:
    """
    Exponential Moving Average (EMA) for the pix2pix baseline.
    Only the generator (G) is updated.
    """
    def __init__(self,
                 model: nn.Module,       
                 pix2pix_cfg: dict,     
                 decay: float = 0.9999,
                 device: str = "cpu"):
        self.decay  = decay
        self.device = torch.device(device)

        # ---------- Re-instantiate the Generator ----------
        self.ema = define_G(
            pix2pix_cfg["in_channels"],
            pix2pix_cfg["out_channels"],
            pix2pix_cfg["ngf"],
            pix2pix_cfg["netG"],
            pix2pix_cfg["norm"],
            not pix2pix_cfg.get("no_dropout", False),
            pix2pix_cfg.get("init_type", "normal"),
            pix2pix_cfg.get("init_gain", 0.02),
            gpu_ids=[]
        ).to(self.device).eval()

        # ---------- Initialize EMA weights ----------
        self.ema.load_state_dict(model.netG.state_dict(), strict=True)

        # ---------- Freeze EMA parameters ----------
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for ema_p, p in zip(self.ema.parameters(), model.netG.parameters()):
            ema_p.data.mul_(d).add_(p.data, alpha=1 - d)

        for ema_b, b in zip(self.ema.buffers(), model.netG.buffers()):
            ema_b.data.mul_(d).add_(b.data, alpha=1 - d)

    def state_dict(self) -> OrderedDict:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict, strict: bool = True):
        self.ema.load_state_dict(state_dict, strict=strict)