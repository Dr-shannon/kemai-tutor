"""应用配置。"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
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
    api_prefix: str = "/api/v1"

    # 默认使用 SQLite 文件，双击即可演示；配置 PostgreSQL 后启用 pgvector。
    database_url: str = "sqlite:///./data/kemai.db"
    seed_demo_data: bool = True

    # demo 不访问网络；openai 使用任意支持 Chat Completions 的兼容服务。
    llm_provider: Literal["demo", "openai"] = "demo"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 45.0
    llm_disable_thinking: bool = False

    # hash 是无密钥的离线检索基线；openai 使用真实 Embedding 服务。
    embedding_provider: Literal["hash", "openai"] = "hash"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 384

    chunk_size: int = 360
    chunk_overlap: int = 60
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.08

    max_tool_rounds: int = 6
    memory_window: int = 10
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: list[str] = Field(default_factory=list)
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """在应用运行期间复用同一份配置。"""

    return Settings()
