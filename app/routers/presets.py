from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.deps import get_db, require_token
from app.models import Preset
from app.schemas import PresetOut

router = APIRouter(prefix="/presets", tags=["presets"], dependencies=[Depends(require_token)])


@router.get("", response_model=list[PresetOut])
def list_presets(db: Session = Depends(get_db)):
    return db.scalars(select(Preset).where(Preset.is_active).order_by(Preset.id)).all()
