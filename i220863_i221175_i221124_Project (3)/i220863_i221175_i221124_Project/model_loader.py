import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    DPMSolverMultistepScheduler
)

DEVICE = "cpu"   # FORCE CPU (no CUDA)

MODELS = {
    "sd15": None,
    "sdxl": None
}


def load_sd15():
    if MODELS["sd15"] is not None:
        return MODELS["sd15"]

    print("[INFO] Loading SD 1.5 base model (CPU)...")

    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    print("[INFO] Applying SD 1.5 LoRA weights (PEFT)...")
    pipe.load_lora_weights(
        "models/sd15_model1",
        weight_name="pytorch_lora_weights.safetensors"
    )

    pipe = pipe.to(DEVICE)

    MODELS["sd15"] = pipe
    print("[INFO] SD 1.5 model loaded successfully.")
    return pipe


def load_sdxl():
    if MODELS["sdxl"] is not None:
        return MODELS["sdxl"]

    print("[INFO] Loading SDXL base model (CPU)...")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float32
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config
    )

    print("[INFO] Applying SDXL LoRA weights (PEFT)...")
    pipe.load_lora_weights(
        "models/sdxl_model1",
        weight_name="pytorch_lora_weights.safetensors"
    )

    pipe = pipe.to(DEVICE)

    MODELS["sdxl"] = pipe
    print("[INFO] SDXL model loaded successfully.")
    return pipe
