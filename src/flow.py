import torch
from src.utils import autocast
class RectifiedFlow:
    @staticmethod
    def sample_t(n, device, scheme="uniform"):
        if scheme == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=device))
        return torch.rand(n, device=device)
    @staticmethod
    def interpolate(x1, x0, t):
        tv = t.view(-1, 1, 1, 1)
        return tv * x1 + (1.0 - tv) * x0, x1 - x0
    @staticmethod
    @torch.no_grad()
    def generate(model, cond, num_steps, noise, device, amp=None):
        x = noise
        dt = 1.0 / num_steps
        for i in range(num_steps):
            t = torch.full((x.shape[0],), i * dt, device=device)
            with autocast(device, amp):
                v = model(x, cond, t)
            x = x + v.float() * dt
        return x
