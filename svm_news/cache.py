"""Outils de cache disque pour éviter de recalculer les entraînements/expériences."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "artifacts" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize(value[k]) for k in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, set):
        return sorted(_normalize(v) for v in value)
    return value


def cache_key(namespace: str, payload: dict[str, Any]) -> str:
    raw = json.dumps({"namespace": namespace, "payload": _normalize(payload)}, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{namespace}_{digest}"


def cache_path(namespace: str, payload: dict[str, Any]) -> Path:
    return CACHE_DIR / f"{cache_key(namespace, payload)}.joblib"


def load_cache(namespace: str, payload: dict[str, Any]) -> Any | None:
    path = cache_path(namespace, payload)
    if path.exists():
        return joblib.load(path)
    return None


def save_cache(namespace: str, payload: dict[str, Any], value: Any) -> Path:
    path = cache_path(namespace, payload)
    joblib.dump(value, path)
    return path
