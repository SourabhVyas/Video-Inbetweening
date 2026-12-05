import torch
import torch.nn as nn
import torch.nn.functional as F
from .dit import Attention, DiffusionTransformer, modulate
class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x, ctx):
        B, N, C = x.shape
        M, h = ctx.shape[1], self.heads
        q = self.q(x).reshape(B, N, h, C // h).transpose(1, 2)
        k, v = self.kv(ctx).reshape(B, M, 2, h, C // h).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))
class CondBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
        self.attn = Attention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(hidden, int(hidden * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(hidden * mlp_ratio), hidden))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
class XAttnBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden, heads)
        self.norm_x = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.norm_c = nn.LayerNorm(hidden, eps=1e-6)
        self.cross = CrossAttention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(hidden, int(hidden * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(hidden * mlp_ratio), hidden))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 9 * hidden))
    def forward(self, x, ctx, c):
        s1, sc1, g1, sx, scx, gx, s2, sc2, g2 = self.adaLN(c).chunk(9, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + gx.unsqueeze(1) * self.cross(modulate(self.norm_x(x), sx, scx), self.norm_c(ctx))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x
class DiffusionTransformerXAttn(DiffusionTransformer):
    def __init__(self, patch_size=2, in_channels=12, out_channels=4, hidden_size=384, depth=12, num_heads=6,
                 mlp_ratio=4.0, cond_depth=2):
        super().__init__(patch_size, in_channels, out_channels, hidden_size, depth, num_heads, mlp_ratio)
        self.cond_channels = (in_channels - out_channels) // 2                       
        self.blocks = nn.ModuleList([XAttnBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.c_embedder = nn.Conv2d(self.cond_channels, hidden_size, patch_size, patch_size)
        self.frame_embed = nn.Parameter(torch.zeros(2, hidden_size))
        self.cond_blocks = nn.ModuleList([CondBlock(hidden_size, num_heads, mlp_ratio) for _ in range(cond_depth)])
        self._init_new()
    def _init_new(self):
        for mod in (self.blocks, self.cond_blocks):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        w = self.c_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.c_embedder.bias)
        nn.init.normal_(self.frame_embed, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.adaLN[-1].weight)
            nn.init.zeros_(b.adaLN[-1].bias)
    def _encode_cond(self, cond, pos):
        C = self.cond_channels
        toks = []
        for k in range(2):
            z = self.c_embedder(cond[:, k * C:(k + 1) * C]).flatten(2).transpose(1, 2)
            toks.append(z + pos + self.frame_embed[k].to(z.dtype))
        x = torch.cat(toks, dim=0)                                                                        
        for blk in self.cond_blocks:
            x = blk(x)
        return torch.cat(x.chunk(2, dim=0), dim=1)                   
    def forward(self, noisy, cond, t, pos_offset=None):
        B, _, H, W = noisy.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, "latent size must be divisible by the patch size"
        gh, gw = H // p, W // p
        x = self.x_embedder(torch.cat([noisy, cond], dim=1)).flatten(2).transpose(1, 2)
        pos = self._pos(gh, gw, x.device, pos_offset).to(x.dtype)
        x = x + pos
        ctx = self._encode_cond(cond, pos)
        c = self.t_embedder(t)
        for blk in self.blocks:
            x = blk(x, ctx, c)
        x = self.final_layer(x, c).reshape(B, gh, gw, p, p, self.out_channels)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(B, self.out_channels, gh * p, gw * p)
