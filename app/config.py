from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_user: str = "avatar"
    postgres_password: str = "avatar"
    postgres_db: str = "avatar_service"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    api_token: str = "dev-token"
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    hf_home: str = "/models"
    data_dir: str = "/data"
    similarity_threshold: float = 0.5
    max_retries: int = 3
    generation_approach: str = "ip_adapter_faceid"
    worker_poll_sec: float = 2.0
    log_level: str = "INFO"

    @property
    def database_url(self) -> str:
        return URL.create(
            "postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


settings = Settings()
