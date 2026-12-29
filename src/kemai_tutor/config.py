"""应用配置。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """从环境变量或本地 .env 文件读取配置。"""

    model_config = SettingsConfigDict(
        env_prefix="KEMAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "课脉课程助教"
    environment: str = "development"


@lru_cache
def get_settings() -> Settings:
    """在应用运行期间复用同一份配置。"""

    return Settings()
