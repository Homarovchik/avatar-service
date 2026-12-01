import secrets

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings
from app.db import SessionLocal

bearer = HTTPBearer(auto_error=False)


def get_db():
    with SessionLocal() as session:
        yield session


def require_token(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
    if cred is None or not secrets.compare_digest(cred.credentials, settings.api_token):
        raise HTTPException(status_code=401, detail="Invalid or missing token")
