from pathlib import Path


MODEL_ID = "moebius-erase"
SIZE = 512
STEPS = 20
GUIDANCE = 2.5
UNET_REPO = "Ouinche/diffusionbear-moebius-erase-fp16"
UNET_REV = "b51cb99232abff5928e11d9e1bca7b3231af392a"
UNET_FILE = "moebius-unet.safetensors"
UNET_BYTES = 452703316
VAE_REPO = "madebyollin/sdxl-vae-fp16-fix"
VAE_REV = "207b116dae70ace3637169f1ddd2434b91b3a8cd"
VAE_FILE = "diffusion_pytorch_model.safetensors"


def complete(path: Path) -> bool:
    unet = path / UNET_FILE
    try:
        return (path / VAE_FILE).is_file() and unet.is_file() and unet.stat().st_size == UNET_BYTES
    except OSError:
        return False
