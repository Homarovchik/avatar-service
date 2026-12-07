import torch
from PIL import Image

from app.generation.face import detect_face, aligned_crop


def build_prompt(preset) -> tuple[str, str]:
    prompt = (
        "professional corporate headshot portrait of a person, "
        f"{preset.outfit_prompt}, {preset.background}, "
        "sharp focus, studio lighting, high quality"
    )
    negative = preset.negative_prompt or "deformed, blurry, cartoon, anime, low quality"
    return prompt, negative


def face_condition(models, image: Image.Image) -> torch.Tensor:
    face = detect_face(models.face_app, image)
    pos = torch.from_numpy(face.normed_embedding).to(dtype=torch.float16)
    pos = pos.unsqueeze(0).unsqueeze(0)      
    neg = torch.zeros_like(pos)              
    return torch.cat([neg, pos], dim=0)      


def generate_once(models, image: Image.Image, preset, seed: int) -> Image.Image:
    prompt, negative = build_prompt(preset)
    embeds = face_condition(models, image)
    models.reset_vram_peak()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return models.pipe(
        prompt=prompt,
        negative_prompt=negative,
        ip_adapter_image_embeds=[embeds],   # список по числу адаптеров: один
        num_inference_steps=30,
        guidance_scale=5.0,
        height=1024,
        width=1024,
        generator=gen,
    ).images[0]
