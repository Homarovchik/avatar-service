import logging
import threading

import torch
from insightface.app import FaceAnalysis

from app.config import settings

from diffusers import UniPCMultistepScheduler

log = logging.getLogger("worker.loader")


class Models:
    """Контейнер моделей + учёт пика VRAM для таблицы generations."""

    def __init__(self, face_app, pipe):
        self.face_app = face_app
        self.pipe = pipe
        self._lock = threading.Lock()

    def reset_vram_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def vram_peak_mb(self) -> int:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.max_memory_allocated() // (1024 * 1024))


_instance: Models | None = None
_lock = threading.Lock()


def _build() -> Models:
    from diffusers import StableDiffusionXLInpaintPipeline

    log.info("Loading InsightFace buffalo_l (det+rec)...")
    face_app = FaceAnalysis(
        name="buffalo_l",
        root=f"{settings.hf_home}/insightface",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],   # GPU целиком под диффузию
    )
    face_app.prepare(ctx_id=-1, det_size=(640, 640))

    

    log.info("Loading SDXL-inpainting fp16 (%s); первый раз = скачивание ~6.5 ГБ в %s",
             settings.inpaint_model_id, settings.hf_home)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        settings.inpaint_model_id,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=False)
    return Models(face_app=face_app, pipe=pipe)


def get_models() -> Models:
    global _instance
    with _lock:
        if _instance is None:
            _instance = _build()
        return _instance
