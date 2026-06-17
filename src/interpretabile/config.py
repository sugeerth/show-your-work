from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    model: str = "gpt2"
    device: str = "auto"
    dtype: str = "auto"
    max_new_tokens: int = 64
    provenance_path: Optional[str] = None

    openrouter_api_key: Optional[str] = None
    openrouter_judges: tuple[str, ...] = field(default_factory=tuple)
    together_api_key: Optional[str] = None
    together_judges: tuple[str, ...] = field(default_factory=tuple)
    hf_api_token: Optional[str] = None
    hf_judges: tuple[str, ...] = field(default_factory=tuple)
    local_judges: tuple[str, ...] = field(default_factory=tuple)


def _split(env: str) -> tuple[str, ...]:
    raw = os.getenv(env, "")
    return tuple(s.strip() for s in raw.split(",") if s.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        model=os.getenv("INTERPRETABILE_MODEL", "gpt2"),
        device=os.getenv("INTERPRETABILE_DEVICE", "auto"),
        dtype=os.getenv("INTERPRETABILE_DTYPE", "auto"),
        max_new_tokens=int(os.getenv("INTERPRETABILE_MAX_NEW_TOKENS", "64")),
        provenance_path=os.getenv("INTERPRETABILE_PROVENANCE_PATH") or None,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_judges=_split("OPENROUTER_JUDGES"),
        together_api_key=os.getenv("TOGETHER_API_KEY") or None,
        together_judges=_split("TOGETHER_JUDGES"),
        hf_api_token=os.getenv("HF_API_TOKEN") or None,
        hf_judges=_split("HF_JUDGES"),
        local_judges=_split("LOCAL_JUDGES"),
    )


def resolve_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(pref: str, device: str):
    import torch

    table = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if pref in table:
        return table[pref]
    if device == "cuda":
        return torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32
