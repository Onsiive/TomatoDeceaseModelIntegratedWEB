"""Automatic path resolution for Code Ocean Capsule and local execution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


# This file lives at <project_root>/code/core/config.py
CODE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = CODE_DIR.parent
PAGES_DIR = CODE_DIR / "pages"
STATIC_DIR = PAGES_DIR / "static"

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_MIME_TYPES: Tuple[str, ...] = (
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
INPUT_IMAGE_SIZE: Tuple[int, int] = (128, 128)


def _resolve_model_dir() -> Tuple[Path, str]:
    """Resolve Models directory, preferring env override, then Code Ocean /Models, then local."""
    env_dir = os.environ.get("MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve(), "env:MODEL_DIR"

    candidates = [
        (Path("/Models"), "code_ocean:/Models"),
        (Path("/models"), "code_ocean:/models"),
        (PROJECT_ROOT / "Models", "local:Models"),
        (PROJECT_ROOT / "models", "local:models"),
        (CODE_DIR / "Models", "local:code/Models"),
    ]
    for path, source in candidates:
        if path.is_dir() and (
            (path / "cnn_model.keras").is_file()
            or (path / "class_indices.json").is_file()
        ):
            return path.resolve(), source

    # Fallback even if files haven't been placed yet
    for path, source in candidates:
        if path.is_dir():
            return path.resolve(), source

    return (PROJECT_ROOT / "Models").resolve(), "default:Models"


def _resolve_data_dir() -> Tuple[Path, str]:
    """Resolve data directory, preferring env override, then Code Ocean /data, then local."""
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve(), "env:DATA_DIR"

    co_data = Path("/data")
    local_data = PROJECT_ROOT / "data"

    # Prefer /data when running inside Code Ocean (when /data exists and either has content or local doesn't)
    if co_data.is_dir():
        has_local_images = local_data.is_dir() and any(
            p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            for p in local_data.rglob("*")
        )
        has_co_images = any(
            p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            for p in co_data.rglob("*")
        )
        if has_co_images or not has_local_images:
            return co_data.resolve(), "code_ocean:/data"

    if local_data.is_dir():
        return local_data.resolve(), "local:data"

    return local_data.resolve(), "default:data"


def _resolve_results_dir() -> Tuple[Path, str]:
    """Resolve results directory, preferring env override, then Code Ocean /results, then local."""
    env_dir = os.environ.get("RESULTS_DIR")
    if env_dir:
        path = Path(env_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path, "env:RESULTS_DIR"

    co_results = Path("/results")
    if co_results.is_dir() and os.access(co_results, os.W_OK):
        return co_results.resolve(), "code_ocean:/results"

    local_results = (PROJECT_ROOT / "results").resolve()
    local_results.mkdir(parents=True, exist_ok=True)
    return local_results, "local:results"


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration for both interactive and reproducible modes."""

    project_root: Path
    code_dir: Path
    pages_dir: Path
    static_dir: Path
    model_dir: Path
    model_dir_source: str
    data_dir: Path
    data_dir_source: str
    results_dir: Path
    results_dir_source: str
    model_path: Path
    class_indices_path: Path
    input_size: Tuple[int, int] = INPUT_IMAGE_SIZE
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    app_title: str = "Tomato Leaf Disease Classification"
    app_version: str = "1.0.0"

    @property
    def is_code_ocean_layout(self) -> bool:
        return any(
            src.startswith("code_ocean:")
            for src in (self.model_dir_source, self.data_dir_source, self.results_dir_source)
        )


def get_config() -> AppConfig:
    """Build and return the active AppConfig."""
    model_dir, model_src = _resolve_model_dir()
    data_dir, data_src = _resolve_data_dir()
    results_dir, results_src = _resolve_results_dir()

    model_path = Path(
        os.environ.get("MODEL_PATH", str(model_dir / "cnn_model.keras"))
    ).expanduser().resolve()
    class_indices_path = Path(
        os.environ.get("CLASS_INDICES_PATH", str(model_dir / "class_indices.json"))
    ).expanduser().resolve()

    return AppConfig(
        project_root=PROJECT_ROOT,
        code_dir=CODE_DIR,
        pages_dir=PAGES_DIR,
        static_dir=STATIC_DIR,
        model_dir=model_dir,
        model_dir_source=model_src,
        data_dir=data_dir,
        data_dir_source=data_src,
        results_dir=results_dir,
        results_dir_source=results_src,
        model_path=model_path,
        class_indices_path=class_indices_path,
    )
