from .dit import DiffusionTransformer
from .dit_xattn import DiffusionTransformerXAttn
from .unet import UNet
def build_model(model_cfg):
    kind = model_cfg["type"]
    args = model_cfg.get("args", {})
    if kind == "unet":
        return UNet(**args)
    if kind == "dit_concat":
        return DiffusionTransformer(**args)
    if kind == "dit_xattn":
        return DiffusionTransformerXAttn(**args)
    raise ValueError(f"Unknown model type: {kind}")
