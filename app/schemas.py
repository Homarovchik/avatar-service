from uuid import UUID

from pydantic import BaseModel, ConfigDict


class JobCreated(BaseModel):
    job_id: UUID


class JobStatusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    status: str
    similarity: float | None = None
    attempts: int
    error: str | None = None
    result_url: str | None = None


class PresetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    background: str
    outfit_prompt: str
