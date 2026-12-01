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
    """СПРИНТ 2: сюда встанет SDXL + face preservation + ArcFace-проверка."""
    time.sleep(2)  # имитация работы
    job.status = "failed"
    job.error = "Generation pipeline not implemented yet (sprint 2)"
    job.finished_at = datetime.now(timezone.utc)


def main() -> None:
    log.info("Worker started (approach=%s, threshold=%.2f)",
             settings.generation_approach, settings.similarity_threshold)
    recovered = False
    while running:
        try:
            with SessionLocal() as s:
                if not recovered:  # один раз за жизнь процесса, при первом живом коннекте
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
