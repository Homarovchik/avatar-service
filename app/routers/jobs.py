import hashlib
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.deps import get_db, require_token
from app.models import Job, Preset
from app.schemas import JobCreated, JobStatusOut

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(require_token)])

MAX_SIZE = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
ALLOWED = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


def validate_image(data_stream) -> str:
    """Validate the encoded image before it is accepted into the job queue."""
    try:
        with Image.open(data_stream) as probe:
            probe.verify()
        data_stream.seek(0)
        with Image.open(data_stream) as image:
            image_format = image.format
            if image_format not in ALLOWED:
                raise HTTPException(
                    400, f"Unsupported format: {image_format}. Use JPEG/PNG/WEBP"
                )
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image dimensions are too large (max {MAX_PIXELS:,} pixels)",
                )
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(400, "File is not a valid image")
    finally:
        data_stream.seek(0)

    return image_format


@router.post("", response_model=JobCreated, status_code=202)
def create_job(
    photo: UploadFile = File(...),
    preset_id: int = Form(...),
    external_ref: str | None = Form(None),
    db: Session = Depends(get_db),
):
    preset = db.get(Preset, preset_id)
    if preset is None or not preset.is_active:
        raise HTTPException(404, "Preset not found or inactive")
    
    data = photo.file.read()
    if len(data) > MAX_SIZE:
        raise HTTPException(400, "File too large (max 15 MB)")
    fmt = validate_image(BytesIO(data))
    
    sha = hashlib.sha256(data).hexdigest()
    existing = db.scalar(
        select(Job).where(Job.photo_sha256 == sha,
                          Job.preset_id == preset_id,
                          Job.status != "failed")
    )
    if existing is not None:
        raise HTTPException(409, f"Duplicate photo, job_id={existing.id}")
    
    if external_ref and len(external_ref) > 36:
        raise HTTPException(400, "external_ref must be <= 36 characters")
    
    job_id = uuid.uuid4()
    inputs = Path(settings.data_dir) / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    input_path = inputs / f"{job_id}.{ALLOWED[fmt]}"
    input_path.write_bytes(data)
    job = Job(id=job_id, preset_id=preset_id, external_ref=external_ref,
              input_path=str(input_path), photo_sha256=sha)
    db.add(job)
    db.commit()
    return JobCreated(job_id=job_id)


@router.post("/raw", response_model=JobCreated, status_code=202)
async def create_job_raw(
    request: Request,
    preset_id: int,
    external_ref: str = "",
    db: Session = Depends(get_db),
):
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty photo body")
    if len(data) > MAX_SIZE:
        raise HTTPException(400, "File too large (max 15 MB)")
    fmt = validate_image(BytesIO(data))
    
    preset = db.get(Preset, preset_id)
    if preset is None or not preset.is_active:
        raise HTTPException(404, "Preset not found or inactive")
    
    sha = hashlib.sha256(data).hexdigest()
    existing = db.scalar(
        select(Job).where(Job.photo_sha256 == sha,
                          Job.preset_id == preset_id,
                          Job.status != "failed")
    )
    if existing is not None:
        raise HTTPException(409, f"Duplicate photo, job_id={existing.id}")
    
    if external_ref and len(external_ref) > 36:
        raise HTTPException(400, "external_ref must be <= 36 characters")
    
    job_id = uuid.uuid4()
    inputs = Path(settings.data_dir) / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    input_path = inputs / f"{job_id}.{ALLOWED[fmt]}"
    input_path.write_bytes(data)
    job = Job(id=job_id, preset_id=preset_id, external_ref=external_ref or None,
              input_path=str(input_path), photo_sha256=sha)
    db.add(job)
    db.commit()
    return JobCreated(job_id=job_id)


@router.get("/{job_id}", response_model=JobStatusOut)
def get_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    out = JobStatusOut.model_validate(job)
    if job.status == "done":
        out.result_url = f"/api/v1/jobs/{job.id}/result"
    return out


@router.get("/{job_id}/result")
def get_result(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status != "done" or not job.output_path:
        raise HTTPException(409, f"Result not ready (status: {job.status})")
    return FileResponse(job.output_path, media_type="image/png")
