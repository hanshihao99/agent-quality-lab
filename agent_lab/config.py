"""Read local model configuration without printing or committing secrets."""

from __future__ import annotations

import os
from pathlib import Path


ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def setting(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if not ENV_FILE.exists():
        return None
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == name:
            value = value.strip().strip('"').strip("'")
            return value or None
    return None
