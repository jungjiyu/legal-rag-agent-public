## File Path: src/core/config.py
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="legal-rag-agent", validation_alias="APP_NAME")
    version: str = Field(default="0.1.0", validation_alias="APP_VERSION")
    environment: str = Field(default="local", validation_alias="APP_ENV")

    openai_api_key: str = Field(validation_alias="OPENAI_API_KEY")


# Pyright는 환경 변수 로딩을 알 수 없어 인자 누락 에러를 띄웁니다.
# 런타임에는 Pydantic이 처리하므로, 정적 분석 에러만 무시합니다.
settings = Settings()  # type: ignore