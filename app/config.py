"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    llm_model: str
    embedding_model: str
    embedding_dim: int
    min_similarity: float
    top_k: int
    documents_dir: Path
    cache_dir: Path
    api_base: str
    request_timeout: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "gemini-embedding-001"
            ).strip(),
            embedding_dim=_env_int("EMBEDDING_DIM", 768),
            min_similarity=_env_float("MIN_SIMILARITY", 0.55),
            top_k=_env_int("TOP_K", 5),
            documents_dir=Path(
                os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "documents"))
            ),
            cache_dir=Path(os.getenv("CACHE_DIR", str(BASE_DIR / ".cache"))),
            api_base=os.getenv(
                "GEMINI_API_BASE",
                "https://generativelanguage.googleapis.com/v1beta",
            ).rstrip("/"),
            request_timeout=_env_float("REQUEST_TIMEOUT", 60.0),
        )
