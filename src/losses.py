import torch
import torch.nn as nn
import torchvision.models as tvm
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps))
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1).features
        self.blocks = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, pred, target):
        x = (pred - self.mean) / self.std
        y = (target - self.mean) / self.std
        loss = 0.0
        for block in self.blocks:
            x, y = block(x), block(y)
            loss = loss + torch.mean(torch.abs(x - y))
        return loss
class AnimationInbetweeningLoss(nn.Module):
    def __init__(self, lambda_char=1.0, lambda_vgg=0.1):
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.vgg = VGGPerceptualLoss()
        self.lambda_char = lambda_char
        self.lambda_vgg = lambda_vgg
    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        lc = self.charbonnier(pred, target)
        lv = self.vgg(pred, target)
        return self.lambda_char * lc + self.lambda_vgg * lv, lc.detach(), lv.detach()
