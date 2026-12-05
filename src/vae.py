import torch
from diffusers import AutoencoderKL
VAE_ID = "stabilityai/sd-vae-ft-mse"
def load_vae(device):
    vae = AutoencoderKL.from_pretrained(VAE_ID).to(device).eval()
    vae.requires_grad_(False)
    return vae
@torch.no_grad()
def encode(vae, x01):
    dist = vae.encode(x01 * 2.0 - 1.0).latent_dist
    sf = vae.config.scaling_factor
    return dist.mean * sf, dist.std * sf
@torch.no_grad()
def decode(vae, z):
    out = vae.decode(z / vae.config.scaling_factor).sample
    return (out / 2.0 + 0.5).clamp(0.0, 1.0)
def set_tiling(vae, h, w):
    if h * w > 1_300_000:
        vae.enable_tiling()
    else:
        vae.disable_tiling()
