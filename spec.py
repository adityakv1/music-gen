from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch

# Load pretrained Riffusion model on CPU
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "riffusion/riffusion-model-v1",
    torch_dtype=torch.float32  # use float32 for CPU
).to("cpu")  # make sure it's CPU

# Load your spectrogram
init_image = Image.open("hum_spectrogram.png").convert("RGB")

# Prompt for style transfer
prompt = "metal guitar"

# Run img2img
result = pipe(prompt=prompt, image=init_image, strength=0.7, guidance_scale=7.5)

# Save generated spectrogram
result.images[0].save("generated_spec.png")
