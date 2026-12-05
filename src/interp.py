import torch
import torch.nn.functional as F
from src.flow import RectifiedFlow
from src.models import build_model
from src.utils import amp_dtype, autocast
from src.vae import decode, encode, load_vae
SIMPLE = ("average", "hold")
def pad_to_multiple(x, m=64):
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, H, W
def make_noise(shape, seeds, device):
    out = []
    for s in seeds:
        g = torch.Generator(device=device).manual_seed(int(s))
        out.append(torch.randn((1,) + tuple(shape), generator=g, device=device))
    return torch.cat(out, dim=0)
def set_vae_tiling(vae, h, w):
    if h * w > 1_300_000:
        vae.enable_tiling()
    else:
        vae.disable_tiling()
class MidpointInterpolator:
    def __init__(self, name, device, ckpt=None, steps=4, vae=None):
        self.name, self.device, self.steps = name, device, steps
        self.amp = amp_dtype(device)
        self.model, self.model_type, self.vae = None, None, None
        if name in SIMPLE:
            return
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        mcfg = blob["cfg"]["model"]
        self.model_type = mcfg["type"]
        self.model = build_model(mcfg).to(device).eval()
        self.model.load_state_dict(blob["ema"])
        if self.model_type in ("dit_concat", "dit_xattn"):
            self.vae = vae if vae is not None else load_vae(device)
    @torch.no_grad()
    def __call__(self, f1, f3, seeds=None):
        if self.name == "hold":
            return f1
        if self.name == "average":
            return (f1 + f3) / 2
        x1, H, W = pad_to_multiple(f1)
        x3, _, _ = pad_to_multiple(f3)
        if self.model_type == "unet":
            with autocast(self.device, self.amp):
                out = self.model(torch.cat([x1, x3], dim=1))
            return out.float().clamp(0, 1)[..., :H, :W]
        set_vae_tiling(self.vae, x1.shape[-2], x1.shape[-1])
        cond = torch.cat([encode(self.vae, x1)[0], encode(self.vae, x3)[0]], dim=1)
        seeds = seeds if seeds is not None else list(range(x1.shape[0]))
        noise = make_noise((4,) + cond.shape[-2:], seeds, self.device)
        z = RectifiedFlow.generate(self.model, cond, self.steps, noise, self.device, self.amp)
        return decode(self.vae, z)[..., :H, :W]
