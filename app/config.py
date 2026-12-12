"""集中配置：所有可调参数都从环境变量 / .env 读取。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

# 让 Chroma / 第三方 SDK 也能读取 .env 中的开关（例如 ANONYMIZED_TELEMETRY）。
# pydantic-settings 只负责把变量映射到 Settings 字段，不会把它们写回 os.environ。
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:
    # python-dotenv 是 requirements 中的依赖；这里做容错，避免影响配置加载。
    pass


class Settings(BaseSettings):
    """应用配置。

    字段名小写，环境变量名自动大写；例如 `llm_model` 对应 `LLM_MODEL`。
    同时兼容 DEEPSEEK_API_KEY / OPENAI_API_KEY 两个常见变量名。
    """

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 应用 ----------
    app_name: str = "智维 AI · 工业设备智能运维专家"
    app_env: Literal["dev", "prod"] = "dev"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # ---------- LLM ----------
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
    )
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_timeout_seconds: int = 90
    llm_max_retries: int = 2

    # ---------- Embedding ----------
    embedding_provider: Literal["hash", "openai"] = "hash"
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("EMBEDDING_API_KEY", "OPENAI_API_KEY"),
    )
    embedding_base_url: str = ""
    embedding_dimensions: int = 384

    # ---------- 路径 ----------
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    knowledge_dir: Path = BASE_DIR / "data" / "knowledge"
    checkpoint_db: Path = BASE_DIR / "data" / "checkpoints.sqlite3"
    ticket_file: Path = BASE_DIR / "data" / "tickets.jsonl"
    equipment_file: Path = BASE_DIR / "data" / "equipment.json"
    static_dir: Path = BASE_DIR / "static"

    # ---------- 记忆 / 向量库 ----------
    checkpointer: Literal["sqlite", "memory"] = "sqlite"
    top_k: int = 4
    chunk_size: int = 520
    chunk_overlap: int = 80

    # ---------- Agent 护栏 ----------
    max_model_calls_per_run: int = 8
    max_tool_calls_per_run: int = 16
    summarization_trigger_tokens: int = 6000
    summarization_keep_messages: int = 12
    enable_pii_redaction: bool = True

    # ---------- Web ----------
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    # ---------- helpers ----------
    def ensure_dirs(self) -> None:
        """创建所有运行时目录（Chroma、SQLite、工单文件所在目录）。"""
        for directory in (
            self.chroma_dir,
            self.knowledge_dir,
            self.checkpoint_db.parent,
            self.ticket_file.parent,
            self.equipment_file.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def effective_embedding_api_key(self) -> str:
        return (self.embedding_api_key or self.llm_api_key).strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
