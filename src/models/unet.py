import torch
import torch.nn as nn
import torch.nn.functional as F
def _groups(c):
    return 8 if c % 8 == 0 else 1
class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(cout), cout),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(cout), cout),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        return self.block(x) + self.skip(x)
class SelfAttention2d(nn.Module):
    def __init__(self, ch, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)                       
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)
class UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=3, base_channels=64):
        super().__init__()
        c = base_channels
        self.enc1 = ResBlock(in_channels, c)
        self.down1 = nn.Conv2d(c, c, 4, 2, 1)
        self.enc2 = ResBlock(c, c * 2)
        self.down2 = nn.Conv2d(c * 2, c * 2, 4, 2, 1)
        self.enc3 = ResBlock(c * 2, c * 4)
        self.down3 = nn.Conv2d(c * 4, c * 4, 4, 2, 1)
        self.enc4 = ResBlock(c * 4, c * 8)
        self.down4 = nn.Conv2d(c * 8, c * 8, 4, 2, 1)
        self.bottleneck = ResBlock(c * 8, c * 16)
        self.attention = SelfAttention2d(c * 16)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 4, 2, 1)
        self.dec4 = ResBlock(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1)
        self.dec3 = ResBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1)
        self.dec2 = ResBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 4, 2, 1)
        self.dec1 = ResBlock(c * 2, c)
        self.final = nn.Sequential(nn.Conv2d(c, out_channels, 3, padding=1), nn.Sigmoid())
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        b = self.attention(self.bottleneck(self.down4(e4)))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.final(d1)
