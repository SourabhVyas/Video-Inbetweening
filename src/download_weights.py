def main():
    from diffusers import AutoencoderKL
    AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
    print("VAE ok")
    import torchvision.models as tvm
    tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
    print("VGG16 (UNet perceptual loss) ok")
    import lpips
    lpips.LPIPS(net="vgg")
    print("LPIPS ok")
    try:
        import piq
        piq.DISTS()
        print("DISTS ok")
    except Exception as e:
        print(f"DISTS skipped: {e}")
if __name__ == "__main__":
    main()
