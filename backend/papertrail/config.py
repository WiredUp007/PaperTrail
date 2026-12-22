from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openalex_api_key: str | None = None

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "papers"

    # On Vercel, requests carry a short-lived token instead, so no key is needed there.
    ai_gateway_api_key: str | None = None
    embedding_model: str = "alibaba/qwen3-embedding-0.6b"
    embedding_dimensions: int = 1024
