from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_user: str = "avatar"
    postgres_password: str = "avatar"
    postgres_db: str = "avatar_service"
    postgres_host: str = "db"
    postgres_port: int = 5432

    api_token: str = "dev-token-change-me"

    inpaint_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    similarity_threshold: float = 0.75
    generation_approach: str = "inpainting"
    max_retries: int = 3
    worker_poll_sec: float = 2.0
    log_level: str = "INFO"

    hf_home: str = "/models"
    data_dir: str = "/data"

    @property
    def database_url(self) -> str:
        """Return a URL-safe SQLAlchemy connection string.

        URL.create handles passwords containing characters such as @, :, / or %.
        """
        return URL.create(
            drivername="postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


settings = Settings()
