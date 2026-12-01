import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from sqlalchemy.orm import Session

from app.config import settings
from app.deps import get_db
from app.models import Job, Preset
from app.schemas import JobCreated, JobStatusOut

router = APIRouter(prefix="/jobs", tags=["jobs"])

MAX_SIZE = 15 * 1024 * 1024
ALLOWED = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


@router.post("", response_model=JobCreated, status_code=202)
def create_job(
    photo: UploadFile = File(...),
    preset_id: int = Form(...),
    external_ref: str | None = Form(None),
    db: Session = Depends(get_db),
):
    if db.get(Preset, preset_id) is None:
        raise HTTPException(404, "Preset not found")

    try:
        fmt = Image.open(photo.file).format
    except Exception:
        raise HTTPException(400, "File is not a valid image")
    if fmt not in ALLOWED:
        raise HTTPException(400, f"Unsupported format: {fmt}. Use JPEG/PNG/WEBP")
    photo.file.seek(0, 2)
    if photo.file.tell() > MAX_SIZE:
        raise HTTPException(400, "File too large (max 15 MB)")
    photo.file.seek(0)

    job_id = uuid.uuid4()
    inputs = Path(settings.data_dir) / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    input_path = inputs / f"{job_id}.{ALLOWED[fmt]}"
    with input_path.open("wb") as f:
        shutil.copyfileobj(photo.file, f)

    job = Job(id=job_id, preset_id=preset_id, external_ref=external_ref,
              input_path=str(input_path))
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
