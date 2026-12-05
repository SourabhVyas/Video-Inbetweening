import math
import torch
import torch.nn as nn
import torch.nn.functional as F
def sincos_pos_embed(dim, gh, gw):
    def emb_1d(d, pos):
        omega = torch.arange(d // 2, dtype=torch.float64) / (d / 2.0)
        omega = 1.0 / (10000 ** omega)
        out = pos.double()[:, None] * omega[None, :]
        return torch.cat([out.sin(), out.cos()], dim=1)
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    return torch.cat([emb_1d(dim // 2, ys.reshape(-1)), emb_1d(dim // 2, xs.reshape(-1))], dim=1).float()
class TimestepEmbedder(nn.Module):
    def __init__(self, hidden, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / (half - 1))
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=1))
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(out.transpose(1, 2).reshape(B, N, C))
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, int(hidden * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden * mlp_ratio), hidden),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x
class FinalLayer(nn.Module):
    def __init__(self, hidden, patch, out_ch):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden, patch * patch * out_ch)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))
class DiffusionTransformer(nn.Module):
    def __init__(self, patch_size=2, in_channels=12, out_channels=4, hidden_size=768, depth=12, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, patch_size, patch_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)
        self._tab = None                                                                 
        self._init_weights()
    def _init_weights(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.bias)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.adaLN[-1].weight)
            nn.init.zeros_(b.adaLN[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
    def _table(self, need_h, need_w, device):
        t = self._tab
        if t is None or t.device != device or t.shape[0] < need_h or t.shape[1] < need_w:
            cur_h = 0 if t is None else t.shape[0]
            cur_w = 0 if t is None else t.shape[1]
            gh, gw = max(need_h, cur_h), max(need_w, cur_w)
            self._tab = sincos_pos_embed(self.hidden_size, gh, gw).to(device).view(gh, gw, -1)
        return self._tab
    def _pos(self, gh, gw, device, offset):
        if offset is None:
            return self._table(gh, gw, device)[:gh, :gw].reshape(1, gh * gw, -1)
        need_h = int(offset[:, 0].max()) + gh
        need_w = int(offset[:, 1].max()) + gw
        tab = self._table(need_h, need_w, device)
        rows = offset[:, 0:1] + torch.arange(gh, device=device)[None, :]           
        cols = offset[:, 1:2] + torch.arange(gw, device=device)[None, :]           
        pos = tab[rows[:, :, None], cols[:, None, :]]                                      
        return pos.reshape(pos.shape[0], gh * gw, -1)
    def forward(self, noisy, cond, t, pos_offset=None):
        B, _, H, W = noisy.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, "latent size must be divisible by the patch size"
        gh, gw = H // p, W // p
        x = self.x_embedder(torch.cat([noisy, cond], dim=1)).flatten(2).transpose(1, 2)
        x = x + self._pos(gh, gw, x.device, pos_offset).to(x.dtype)
        c = self.t_embedder(t)
        for blk in self.blocks:
            x = blk(x, c)
        x = self.final_layer(x, c).reshape(B, gh, gw, p, p, self.out_channels)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(B, self.out_channels, gh * p, gw * p)
