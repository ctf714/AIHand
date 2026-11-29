"""Runtime configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    """Application settings shared across palm_core and API."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # DeepSeek API (OpenAI-compatible)
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL"
    )
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")
    deepseek_timeout: float = Field(default=30.0, alias="DEEPSEEK_TIMEOUT")
    enable_deepseek_classifier: bool = Field(
        default=True, alias="ENABLE_DEEPSEEK_CLASSIFIER"
    )
    enable_deepseek_interpreter: bool = Field(
        default=True, alias="ENABLE_DEEPSEEK_INTERPRETER"
    )

    # Local model artifact paths
    hand_landmarker_path: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "models" / "hand_landmarker.task",
        alias="HAND_LANDMARKER_PATH",
    )
    seg_model_path: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "models" / "palm_seg_best.onnx",
        alias="SEG_MODEL_PATH",
    )
    seg_checkpoint_path: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "checkpoints" / "palm_seg_best.pt",
        alias="SEG_CHECKPOINT_PATH",
    )

    # Storage & runtime
    storage_dir: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "uploads", alias="STORAGE_DIR"
    )
    database_path: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "aihand.db", alias="DATABASE_PATH"
    )
    roi_size: int = Field(default=512, alias="ROI_SIZE")
    device: str = Field(default="auto", alias="DEVICE")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
