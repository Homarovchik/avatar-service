"""Интеграционные тесты Avatar Service API.

Требования: запущенные контейнеры api и db, переменные окружения
API_TOKEN и API_BASE из .env (или окружения). Воркер должен быть
остановлен, чтобы тестовые задания не уходили в генерацию.
"""
import io
import os

import httpx
import pytest
from PIL import Image
import random

BASE = os.environ.get("API_BASE", "http://localhost:8000")
TOKEN = os.environ["API_TOKEN"]
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
RAW_HEADERS = {**HEADERS, "Content-Type": "application/octet-stream"}




def _png(width: int = 128, height: int = 128) -> bytes:
    """Минимальный валидный PNG без лица, с уникальным хешем."""
    img = Image.new("RGB", (width, height), (200, 200, 200))
    img.putpixel((0, 0), (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client() -> httpx.Client:
    with httpx.Client(base_url=BASE, timeout=30) as c:
        yield c


# --- T01: маршрут пресетов доступен и требует авторизации ---
def test_presets_requires_auth(client: httpx.Client) -> None:
    """Без токена GET /api/v1/presets возвращает 401 (RV07, RV15)."""
    r = client.get("/api/v1/presets")
    assert r.status_code == 401


def test_presets_returns_active_list(client: httpx.Client) -> None:
    """С токеном возвращается непустой список активных пресетов (RV01)."""
    r = client.get("/api/v1/presets", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and len(body) >= 1
    assert all("id" in p and "name" in p for p in body)


# --- T02: создание задания через raw-эндпоинт ---
def test_create_job_raw_returns_202(client: httpx.Client) -> None:
    """POST /api/v1/jobs/raw с валидным PNG возвращает 202 и job_id (R1)."""
    r = client.post(
        "/api/v1/jobs/raw",
        params={"preset_id": 1, "external_ref": "pytest-t02"},
        content=_png(),
        headers=RAW_HEADERS,
    )
    assert r.status_code == 202
    assert "job_id" in r.json()


# --- T03: ограничение размера файла ---
def test_oversized_photo_rejected(client: httpx.Client) -> None:
    """Тело больше 15 МБ отклоняется с 400, задание не создаётся (R3)."""
    r = client.post(
        "/api/v1/jobs/raw",
        params={"preset_id": 1},
        content=b"\x00" * (15 * 1024 * 1024 + 1),
        headers=RAW_HEADERS,
    )
    assert r.status_code == 400


# --- T04: идемпотентность приёма ---
def test_duplicate_photo_returns_409(client: httpx.Client) -> None:
    """Повторный POST того же фото с тем же пресетом возвращает 409 (RV11/R2)."""
    data = _png()
    params = {"preset_id": 1, "external_ref": "pytest-t04"}
    r1 = client.post(
        "/api/v1/jobs/raw", params=params, content=data, headers=RAW_HEADERS
    )
    r2 = client.post(
        "/api/v1/jobs/raw", params=params, content=data, headers=RAW_HEADERS
    )
    assert r1.status_code == 202
    assert r2.status_code == 409
    assert r1.json()["job_id"] in r2.json().get("detail", "")


# --- T05: несуществующий job_id ---
def test_unknown_job_id_returns_404(client: httpx.Client) -> None:
    """GET /api/v1/jobs/{id} для несуществующего id возвращает 404 (R3)."""
    r = client.get(
        "/api/v1/jobs/00000000-0000-0000-0000-000000000000", headers=HEADERS
    )
    assert r.status_code == 404

@pytest.fixture(scope="module", autouse=True)
def cleanup_test_jobs(client: httpx.Client):
    yield
    # после всех тестов модуля подчищаем созданные записи
    import os, psycopg2
    try:
        conn = psycopg2.connect(
            host="localhost", port=5433,
            user=os.environ.get("POSTGRES_USER", "avatar"),
            password=os.environ.get("POSTGRES_PASSWORD", "avatar"),
            dbname=os.environ.get("POSTGRES_DB", "avatar_service"),
        )
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE external_ref LIKE 'pytest-%'")
        conn.close()
    except Exception:
        pass