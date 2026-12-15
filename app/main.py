from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Response
from sqlalchemy import select, text

from app import models
from app.db import SessionLocal
from app.deps import get_db, require_token
from app.routers import jobs, presets

DEFAULT_PRESETS = [
    dict(
        name="Классический светлый",
        background="cool light gray vertical studio gradient",
        outfit_prompt=(
            "a tailored silver-gray business suit jacket in a light cool gray tone, "
            "clearly visible structured jacket lapels, a crisp white collared dress shirt, "
            "open shirt collar, no necktie; formal understated corporate attire"
        ),
        negative_prompt=(
            "t-shirt, tee shirt, crew-neck shirt, hoodie, sweatshirt, sweater, "
            "turtleneck, polo shirt, cardigan, casual clothes, sportswear, "
            "black casual shirt, necktie, bow tie, zipper, necklace, "
            "cartoon, illustration, deformed, blurry, low quality"
        ),
        params={
            "background_top": [248, 248, 250],
            "background_bottom": [212, 214, 220],
            "num_inference_steps": 35,
            "guidance_scale": 8.0,
            "strength": 0.99,
        },
    ),
    dict(
        name="Бренд-синий",
        background="deep corporate blue vertical studio gradient",
        outfit_prompt=(
            "a tailored dark navy-blue business suit jacket, clearly visible structured "
            "jacket lapels, a crisp white collared dress shirt, and a clearly visible "
            "dark navy necktie; the tie is worn properly under the shirt collar; "
            "formal executive corporate attire"
        ),
        negative_prompt=(
            "t-shirt, tee shirt, crew-neck shirt, hoodie, sweatshirt, sweater, "
            "turtleneck, polo shirt, cardigan, casual clothes, sportswear, "
            "open casual collar, missing tie, no tie, bow tie, zipper, necklace, "
            "cartoon, illustration, deformed, blurry, low quality"
        ),
        params={
            "background_top": [30, 70, 140],
            "background_bottom": [12, 32, 74],
            "num_inference_steps": 35,
            "guidance_scale": 8.0,
            "strength": 0.99,
        },
    ),
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    with SessionLocal() as s:
        if s.scalar(select(models.Preset.id).limit(1)) is None:
            s.add_all([models.Preset(**p) for p in DEFAULT_PRESETS])
            s.commit()
    yield


app = FastAPI(title="Corporate Avatar Service", version="0.1.0", lifespan=lifespan)
app.include_router(jobs.router, prefix="/api/v1", dependencies=[Depends(require_token)])
app.include_router(presets.router, prefix="/api/v1", dependencies=[Depends(require_token)])


@app.get("/health")
def health(response: Response, db=Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "db": "ok"}
    except Exception:
        response.status_code = 503
        return {"status": "degraded", "db": "unavailable"}
