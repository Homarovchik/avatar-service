import logging
import os
import threading
from dataclasses import dataclass

import torch

from app.config import settings

os.environ.setdefault("HF_HOME", settings.hf_home)

log = logging.getLogger("worker.models")

_lock = threading.Lock()
_instance = None


@dataclass
class Models:
    face_app: object   
    pipe: object      

    def vram_peak_mb(self) -> int:
        return int(torch.cuda.max_memory_allocated() // (1024 * 1024))

    def reset_vram_peak(self) -> None:
        torch.cuda.reset_peak_memory_stats()


def _build() -> Models:
    from insightface.app import FaceAnalysis
    from diffusers import StableDiffusionXLPipeline

    log.info("Loading InsightFace buffalo_l (det+rec)...")
    face_app = FaceAnalysis(
        name="buffalo_l",
        root=f"{settings.hf_home}/insightface",
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    log.info("Loading SDXL fp16 (%s); первый раз = скачивание в %s, это долго",
             settings.model_id, settings.hf_home)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        settings.model_id,
        dtype=torch.float16,    
        variant="fp16",
        use_safetensors=True,
    )
    pipe.load_ip_adapter(
        "h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid_sdxl.bin",          # plain FaceID, без plus
        image_encoder_folder=None,
        image_proj_model_type="faceid",
    )
    pipe.load_lora_weights(
        "h94/IP-Adapter-FaceID",
        weight_name="ip-adapter-faceid_sdxl_lora.safetensors",
    )
    pipe.set_ip_adapter_scale(0.7)

    pipe.enable_model_cpu_offload()   
    pipe.vae.enable_tiling() 
    pipe.set_progress_bar_config(disable=True)
    return Models(face_app=face_app, pipe=pipe)


def get_models() -> Models:
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = _build()
                log.info("Models loaded; VRAM allocated: %d MB",
                         int(torch.cuda.memory_allocated() // (1024 * 1024)))
    return _instance