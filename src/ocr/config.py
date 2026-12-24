"""Nạp cấu hình model/routing và đường dẫn repo."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("OCR_CONFIG_DIR", REPO_ROOT / "config"))


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_models_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    cfg = load_yaml(path or CONFIG_DIR / "models.yaml")
    models = cfg.get("models") or {}
    base_override = os.environ.get("OCR_MODEL_BASE_URL")
    if base_override:
        for m in models.values():
            m["base_url"] = base_override
    return models


def load_routing_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIG_DIR / "routing.yaml")


def data_dir() -> Path:
    return Path(os.environ.get("OCR_DATA_DIR", REPO_ROOT / "data"))


def db_path() -> Path | None:
    val = os.environ.get("OCR_DB_PATH")
    return Path(val) if val else None
