from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Response
from sqlalchemy import select, text

from app import models  # noqa: F401 — регистрация моделей
from app.db import SessionLocal
from app.deps import get_db, require_token
from app.routers import jobs, presets

DEFAULT_PRESETS = [
    dict(name="Классический светлый",
         background="soft light gray gradient studio background",
         outfit_prompt="professional business suit, white shirt, corporate headshot",
         negative_prompt="casual clothes, cartoon, deformed, blurry"),
    dict(name="Бренд-синий",
         background="solid corporate blue background",
         outfit_prompt="dark navy business suit, corporate headshot",
         negative_prompt="casual clothes, cartoon, deformed, blurry"),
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
