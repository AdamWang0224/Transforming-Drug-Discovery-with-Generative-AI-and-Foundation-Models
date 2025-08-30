import torch
import torch.nn as nn
from torchvision.models import vgg16
from torchvision import transforms
from src.model.pix2pix_net_blocks import define_G, define_D, GANLoss


class Pix2Pix(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model_cfg = cfg
        self.netG = define_G(
            model_cfg.in_channels, model_cfg.out_channels, model_cfg.ngf,
            model_cfg.netG, model_cfg.norm, not model_cfg.no_dropout,
            model_cfg.init_type, model_cfg.init_gain, []
        )
        self.netD = define_D(
            model_cfg.in_channels + model_cfg.out_channels, model_cfg.ndf, model_cfg.netD,
            model_cfg.n_layers_D, model_cfg.norm, model_cfg.init_type, model_cfg.init_gain, []
        )

        self.criterionGAN = GANLoss(model_cfg.gan_mode)
        self.criterionL1  = nn.L1Loss()
        self.lambda_L1    = model_cfg.lambda_L1

    def forward(self, real_A):
        return self.netG(real_A)
    


class VGGPerceptualLoss(nn.Module):
    def __init__(self, resize=False, layer_ids=(3, 8, 15, 22)):
        super().__init__()
        vgg_feat = vgg16(weights='IMAGENET1K_V1').features   # torchvision>=0.13
        self.slices = nn.ModuleList()
        prev = 0
        for lid in layer_ids:
            self.slices.append(nn.Sequential(*vgg_feat[prev:lid]))
            prev = lid
        for p in self.parameters():
            p.requires_grad_(False)
        # ImageNet mean and std
        self.register_buffer('mean', torch.tensor([0.485,0.456,0.406])[None,:,None,None])
        self.register_buffer('std',  torch.tensor([0.229,0.224,0.225])[None,:,None,None])
        self.resize = resize
        if resize:
            self.pool = nn.AdaptiveAvgPool2d((224,224))

    def forward(self, x, y):
        """x,y: [B,3,H,W] in [0,1]"""

        if self.resize:
            x = self.pool(x)
            y = self.pool(y)
        x = (x - self.mean)/self.std
        y = (y - self.mean)/self.std
        loss = 0
        for f in self.slices:
            x = f(x)
            y = f(y)
            loss += torch.nn.functional.l1_loss(x, y)
        return loss