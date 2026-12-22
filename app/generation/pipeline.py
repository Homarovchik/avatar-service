import logging

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from rembg import new_session, remove

from app.generation.face import detect_face

log = logging.getLogger("worker.pipeline")

FACE_FRAC = 0.38
HEADROOM = 0.35
FEATHER = 0.01
ALPHA_BLUR = 2
FACE_RESTORE_BLUR = 3
OUT_W, OUT_H = 768, 1024

# Fallback for databases created before preset.params stored gradient colors.
PRESET_BG = {
    1: ((248, 248, 250), (212, 214, 220)),
    2: ((30, 70, 140), (12, 32, 74)),
}

_person_session = None


def _person_mask(crop: Image.Image) -> Image.Image:
    global _person_session
    if _person_session is None:
        _person_session = new_session("u2net_human_seg")
    return remove(crop, session=_person_session, only_mask=True)


def make_background(preset, size: tuple[int, int]) -> Image.Image:
    """Build the selected preset's vertical gradient background."""
    params = getattr(preset, "params", None) or {}
    fallback = PRESET_BG.get(getattr(preset, "id", 1), PRESET_BG[1])
    top = params.get("background_top", fallback[0])
    bottom = params.get("background_bottom", fallback[1])

    # Fail clearly for malformed preset values instead of making a broken image.
    if (len(top) != 3 or len(bottom) != 3
            or any(not 0 <= int(v) <= 255 for v in (*top, *bottom))):
        raise ValueError("Preset background colors must be RGB triples (0..255)")

    top = np.asarray(top, dtype=np.float32)
    bottom = np.asarray(bottom, dtype=np.float32)
    w, h = size
    grad = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = (top[None, None, :] * (1 - grad)
           + bottom[None, None, :] * grad).astype(np.uint8)
    return Image.fromarray(np.repeat(arr, w, axis=1), mode="RGB")


def build_prompt(preset) -> tuple[str, str]:
    outfit = (getattr(preset, "outfit_prompt", None) or "").strip()
    prompt = (
        "photorealistic professional corporate head-and-shoulders portrait of the same person, "
        f"{outfit}, "
        "the business jacket must be clearly visible across the shoulders and upper chest, "
        "show the jacket lapels and the shirt collar clearly, realistic tailored fabric, "
        "natural proportions, preserve the person's original identity and facial features, "
        "sharp focus, soft professional studio lighting"
    )
    negative = ", ".join(filter(None, [
        getattr(preset, "negative_prompt", None),
        "casual clothes, t-shirt, hoodie, sweatshirt, sweater, turtleneck, crew neck, polo shirt",
        "text, watermark, logo, signature, username",
        "different person, changed identity, altered facial features, asymmetrical eyes",
        "deformed, blurry, low quality",
    ]))
    return prompt, negative


def portrait_crop_and_mask(image: Image.Image, face, ratio: tuple[int, int] = (3, 4)):
    w, h = image.size
    x0, y0, x1, y1 = (float(v) for v in face.bbox)
    _bw, bh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2

    crop_h = bh / FACE_FRAC
    crop_w = crop_h * ratio[0] / ratio[1]
    if crop_w > w:
        crop_w = float(w)
        crop_h = crop_w * ratio[1] / ratio[0]
    if crop_h > h:
        crop_h = float(h)
        crop_w = crop_h * ratio[0] / ratio[1]

    left = min(max(cx - crop_w / 2, 0), max(w - crop_w, 0))
    top = min(max(y0 - HEADROOM * bh, 0), max(h - crop_h, 0))
    box = (int(left), int(top), int(left + crop_w), int(top + crop_h))
    crop = image.crop(box).resize((OUT_W, OUT_H), Image.LANCZOS)

    sx = OUT_W / (box[2] - box[0])
    sy = OUT_H / (box[3] - box[1])
    person = _person_mask(crop)

    # The same enlarged oval is used both to exclude the face from inpainting
    # and to restore the original face pixels after generation.
    fx0, fy0 = (x0 - left) * sx, (y0 - top) * sy
    fx1, fy1 = (x1 - left) * sx, (y1 - top) * sy
    face_w, face_h = fx1 - fx0, fy1 - fy0
    center_x, center_y = (fx0 + fx1) / 2, (fy0 + fy1) / 2
    rx, ry = face_w * 0.65, face_h * 0.78
    face_oval = (
        center_x - rx, center_y - ry,
        center_x + rx, center_y + ry,
    )

    inpaint_mask = person.copy()
    ImageDraw.Draw(inpaint_mask).ellipse(face_oval, fill=0)
    inpaint_mask = inpaint_mask.filter(
        ImageFilter.GaussianBlur(max(1, int(OUT_H * FEATHER)))
    )

    face_restore_mask = Image.new("L", (OUT_W, OUT_H), 0)
    ImageDraw.Draw(face_restore_mask).ellipse(face_oval, fill=255)
    face_restore_mask = face_restore_mask.filter(
        ImageFilter.GaussianBlur(FACE_RESTORE_BLUR)
    )

    alpha = person.filter(ImageFilter.MinFilter(3)).filter(
        ImageFilter.GaussianBlur(ALPHA_BLUR)
    )
    return crop, inpaint_mask, alpha, face_restore_mask


def generate_once(models, image: Image.Image, preset, seed: int) -> Image.Image:
    torch.cuda.empty_cache()
    face = detect_face(models.face_app, image)
    crop, mask, alpha, face_restore_mask = portrait_crop_and_mask(image, face)
    prompt, negative = build_prompt(preset)
    log.info("prompt: %s | negative: %s", prompt, negative)

    params = getattr(preset, "params", None) or {}
    steps = int(params.get("num_inference_steps", 35))
    guidance = float(params.get("guidance_scale", 8.0))
    strength = float(params.get("strength", 0.99))
    if not 1 <= steps <= 100:
        raise ValueError("num_inference_steps must be between 1 and 100")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    if not 0.0 <= guidance <= 30.0:
        raise ValueError("guidance_scale must be between 0 and 30")

    models.reset_vram_peak()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inpainted = models.pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=crop,
        mask_image=mask,
        num_inference_steps=steps,
        guidance_scale=guidance,
        strength=strength,
        height=OUT_H,
        width=OUT_W,
        generator=gen,
    ).images[0]

    # Inpainting's unmasked region is intended to remain intact, but restore
    # the original face pixels explicitly to protect identity from drift.
    inpainted = Image.composite(crop, inpainted, face_restore_mask)

    if alpha.size != inpainted.size:
        alpha = alpha.resize(inpainted.size, Image.LANCZOS)
    bg = make_background(preset, inpainted.size)
    return Image.composite(inpainted, bg, alpha)
