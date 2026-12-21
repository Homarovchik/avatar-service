import logging
import signal
import time
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.db import SessionLocal
from app.models import Job

logging.basicConfig(level=settings.log_level,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("worker")

running = True


def _stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)


def process_job(job: Job) -> None:
    import random
    import time
    from pathlib import Path

    from PIL import Image, ImageOps

    from app.db import SessionLocal
    from app.generation.face import FaceNotFoundError, cosine_similarity, face_embedding
    from app.generation.loader import get_models
    from app.generation.pipeline import generate_once
    from app.models import Generation, Preset

    m = get_models()
    with Image.open(job.input_path) as source_image:
        src = ImageOps.exif_transpose(source_image).convert("RGB")
    try:
        orig_emb = face_embedding(m.face_app, src)
    except FaceNotFoundError as e:
        job.status = "failed"
        job.error = str(e)
        job.finished_at = datetime.now(timezone.utc)
        return

    with SessionLocal() as s:
        preset = s.get(Preset, job.preset_id)

    out_dir = Path(settings.data_dir) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_sim, best_path = -1.0, None

    for attempt in range(1, settings.max_retries + 1):
        seed = random.randint(0, 2**31 - 1)
        t0 = time.perf_counter()
        img = generate_once(m, src, preset, seed)
        dur = time.perf_counter() - t0
        vram = m.vram_peak_mb()
        path = out_dir / f"{job.id}_a{attempt}.png"
        img.save(path)
        try:
            sim = cosine_similarity(orig_emb, face_embedding(m.face_app, img))
        except FaceNotFoundError:
            sim = 0.0
        with SessionLocal() as s:
            s.add(Generation(job_id=job.id, approach=settings.generation_approach,
                             seed=seed, similarity=sim, output_path=str(path),
                             duration_sec=dur, vram_peak_mb=vram))
            s.commit()
        log.info("Job %s attempt %d: similarity=%.3f (%.1fs, %d MB)",
                 job.id, attempt, sim, dur, vram)
        if sim > best_sim:
            best_sim, best_path = sim, path
        if sim >= settings.similarity_threshold:
            job.status = "done"
            job.output_path = str(path)
            job.similarity = sim
            job.finished_at = datetime.now(timezone.utc)
            return

    job.status = "failed"
    job.similarity = best_sim if best_path else None
    job.output_path = str(best_path) if best_path else None
    job.error = (f"best similarity {best_sim:.3f} below threshold "
                 f"{settings.similarity_threshold} after {settings.max_retries} attempts")
    job.finished_at = datetime.now(timezone.utc)


def main() -> None:
    log.info("Worker started (approach=%s, threshold=%.2f)",
             settings.generation_approach, settings.similarity_threshold)
    recovered = False
    while running:
        try:
            with SessionLocal() as s:
                if not recovered:  
                    n = (s.query(Job)
                          .filter(Job.status == "processing")
                          .update({"status": "queued"}))
                    s.commit()
                    if n:
                        log.warning("Requeued %d orphaned jobs", n)
                    recovered = True

                job = s.scalars(
                    select(Job).where(Job.status == "queued")
                    .order_by(Job.created_at)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                ).first()
                if job is None:
                    s.commit()
                    time.sleep(settings.worker_poll_sec)
                    continue
                job.status = "processing"
                job.attempts += 1
                s.commit()
                log.info("Job %s -> processing", job.id)
                try:
                    process_job(job)
                except Exception as e:
                    log.exception("Job %s crashed", job.id)
                    job.status = "failed"
                    job.error = str(e)
                    job.finished_at = datetime.now(timezone.utc)
                s.commit()
                log.info("Job %s -> %s", job.id, job.status)
        except SQLAlchemyError:
            log.warning("DB unavailable or schema not ready, retry in %.1fs",
                        settings.worker_poll_sec)
            time.sleep(settings.worker_poll_sec)


if __name__ == "__main__":
    main()
