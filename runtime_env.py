"""Shared runtime environment and Gradio allowed_paths helpers for Irodori-TTS."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def ensure_runtime_env() -> dict[str, str]:
    """Configure repo-relative cache and temporary directories to avoid writing to system drives."""
    hf_home = REPO_ROOT / "hf_cache"
    hf_datasets = hf_home / "datasets"
    torch_home = hf_home / "torch"
    tmp_dir = REPO_ROOT / ".tmp"
    gradio_tmp = tmp_dir / "gradio"

    for directory in (hf_home, hf_datasets, torch_home, tmp_dir, gradio_tmp):
        directory.mkdir(parents=True, exist_ok=True)

    defaults = {
        "HF_HOME": str(hf_home),
        "HF_DATASETS_CACHE": str(hf_datasets),
        "TORCH_HOME": str(torch_home),
        "GRADIO_TEMP_DIR": str(gradio_tmp),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for key, val in defaults.items():
        os.environ.setdefault(key, val)

    # Windows sets TEMP/TMP to C:\...\AppData\Local\Temp by default, so setdefault() would skip them.
    system_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/").lower()
    for key in ("TEMP", "TMP"):
        current = os.environ.get(key, "").strip()
        if (
            not current
            or current.lower().startswith(f"{system_drive}\\")
            or current.lower().startswith(f"{system_drive}/")
        ):
            os.environ[key] = str(tmp_dir)
    tempfile.tempdir = os.environ["TEMP"]

    return os.environ.copy()


def _resolve_allowed_base(raw_path: str | Path | None) -> Path | None:
    """Resolve an extra allowed directory, stripping %placeholder% tail segments safely."""
    if raw_path is None:
        return None
    raw = str(raw_path).strip()
    if not raw:
        return None

    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate

    parts: list[str] = []
    for part in candidate.parts:
        if "%" in part:
            break
        parts.append(part)
    if not parts:
        return None

    resolved = Path(*parts).resolve(strict=False)
    # Never allow an entire drive root (e.g. "D:\\" or "/") implicitly.
    if resolved.anchor and resolved == Path(resolved.anchor):
        return None
    return resolved


def build_allowed_paths(*extra_paths: str | Path | None) -> list[str]:
    """Return minimal dynamic allowed_paths for Gradio without exposing whole drives."""
    candidates: list[Path | None] = [
        REPO_ROOT,
        REPO_ROOT / "data",
        REPO_ROOT / "outputs",
        REPO_ROOT / "models",
        REPO_ROOT / ".tmp",
    ]
    for extra in extra_paths:
        candidates.append(_resolve_allowed_base(extra))

    seen: list[str] = []
    for item in candidates:
        if item is None:
            continue
        text = str(item.resolve(strict=False))
        if text not in seen:
            seen.append(text)
    return seen


def is_path_within_allowed(target_path: str | Path, allowed_paths: list[str]) -> bool:
    """Return True if target_path resides inside any directory in allowed_paths."""
    try:
        resolved_target = Path(target_path).resolve(strict=False)
    except Exception:
        return False

    for raw_allowed in allowed_paths:
        try:
            allowed_dir = Path(raw_allowed).resolve(strict=False)
            if resolved_target.is_relative_to(allowed_dir):
                return True
        except Exception:
            continue
    return False
