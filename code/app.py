"""FastAPI single-port server for Tomato Leaf Disease Classification.

Serves both the clean HTML/CSS/JS frontend from `code/pages/` and real read-only
CNN inference API endpoints for interactive use locally or in a Code Ocean Cloud Workstation.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

# Ensure `code/` is importable regardless of current working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import get_config  # noqa: E402
from core.disease_catalog import build_disease_list  # noqa: E402
from core.html_exporter import generate_single_prediction_report_html  # noqa: E402
from core.predictor import TomatoDiseasePredictor  # noqa: E402
from core.preprocessing import ImageValidationError  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("tomato_leaf_app")

config = get_config()
predictor = TomatoDiseasePredictor(
    model_path=config.model_path,
    class_indices_path=config.class_indices_path,
    input_size=config.input_size,
)

# Thread-safe cache holding the latest self-contained HTML report
_report_lock = threading.Lock()
_latest_report: Dict[str, Optional[str]] = {
    "html": None,
    "filename": None,
}


def _safe_report_filename(source_name: str, predicted_label: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(source_name).stem).strip("_") or "leaf"
    label = re.sub(r"[^a-zA-Z0-9_-]+", "_", predicted_label).strip("_").lower() or "prediction"
    return f"tomato_report_{stem}_{label}.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the Keras model read-only at startup."""
    logger.info("Starting %s v%s", config.app_title, config.app_version)
    logger.info(
        "Resolved paths | models=%s (%s) | data=%s (%s) | results=%s (%s)",
        config.model_dir,
        config.model_dir_source,
        config.data_dir,
        config.data_dir_source,
        config.results_dir,
        config.results_dir_source,
    )
    try:
        predictor.load()
        info = predictor.get_model_info(include_layers=False)
        logger.info(
            "Model loaded read-only | name=%s | classes=%s | loader=%s | keras=%s",
            info.get("name"),
            info.get("num_classes"),
            info.get("loader_mode"),
            info.get("runtime_keras_version"),
        )
    except Exception as exc:
        logger.exception("Failed to load model during startup: %s", exc)
    yield


app = FastAPI(
    title=config.app_title,
    version=config.app_version,
    description="Read-only CNN web application for 10-class tomato leaf disease classification.",
    lifespan=lifespan,
)

if config.static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(config.static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the single-page web interface."""
    index_path = config.pages_dir / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def health_check():
    """Report real runtime health, model load status, and resolved paths."""
    model_info = predictor.get_model_info(include_layers=False)
    status_ok = predictor.is_ready
    with _report_lock:
        has_report = _latest_report["html"] is not None

    return {
        "status": "ok" if status_ok else "degraded",
        "model_loaded": status_ok,
        "load_error": predictor.load_error,
        "has_latest_report": has_report,
        "app": {
            "title": config.app_title,
            "version": config.app_version,
            "input_size": list(config.input_size),
            "max_upload_mb": round(config.max_upload_bytes / (1024 * 1024), 1),
        },
        "paths": {
            "model_dir": str(config.model_dir),
            "model_dir_source": config.model_dir_source,
            "data_dir": str(config.data_dir),
            "data_dir_source": config.data_dir_source,
            "results_dir": str(config.results_dir),
            "results_dir_source": config.results_dir_source,
            "model_exists": config.model_path.is_file(),
            "class_indices_exists": config.class_indices_path.is_file(),
        },
        "model": model_info,
    }


@app.get("/api/model-info")
async def model_info_endpoint():
    """Return full factual architecture metadata read from cnn_model.keras."""
    if not predictor.is_ready:
        raise HTTPException(
            status_code=503,
            detail=predictor.load_error or "Model is not loaded yet.",
        )
    return predictor.get_model_info(include_layers=True)


@app.get("/api/diseases")
async def list_diseases():
    """Return the 10 supported tomato leaf classes in exact class_indices.json order."""
    if not predictor.is_ready:
        # Attempt reading class_indices.json directly even if model failed to load
        try:
            from core.predictor import load_class_mapping

            names = load_class_mapping(config.class_indices_path)
            return {
                "count": len(names),
                "source": "class_indices.json",
                "diseases": build_disease_list(names),
            }
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Disease mapping unavailable: {exc}",
            ) from exc

    names = predictor.class_names
    return {
        "count": len(names),
        "source": "class_indices.json",
        "diseases": build_disease_list(names),
    }


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    """Run real end-to-end preprocessing and read-only CNN inference on an uploaded image."""
    if not predictor.is_ready:
        raise HTTPException(
            status_code=503,
            detail=predictor.load_error or "CNN model is not available for inference.",
        )

    filename = Path(file.filename or "uploaded_leaf.jpg").name
    try:
        image_bytes = await file.read()
        result = predictor.predict_bytes(
            image_bytes=image_bytes,
            filename=filename,
            include_preview_data_url=True,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Inference failed for '%s': %s", filename, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {exc}",
        ) from exc

    # Build and cache the latest downloadable self-contained HTML report
    model_info = predictor.get_model_info(include_layers=False)
    report_html = generate_single_prediction_report_html(result=result, model_info=model_info)
    report_name = _safe_report_filename(filename, result.predicted_label)

    with _report_lock:
        _latest_report["html"] = report_html
        _latest_report["filename"] = report_name

    # Best-effort persist to results/ directory so Code Ocean users can also inspect the file
    saved_to_results = False
    try:
        config.results_dir.mkdir(parents=True, exist_ok=True)
        (config.results_dir / "latest_classification_report.html").write_text(
            report_html, encoding="utf-8"
        )
        saved_to_results = True
    except OSError as exc:
        logger.warning("Could not save latest report to %s: %s", config.results_dir, exc)

    payload = result.to_api_dict(include_preview=False)
    payload["report_ready"] = True
    payload["report_download_url"] = "/api/report/latest"
    payload["report_filename"] = report_name
    payload["saved_to_results"] = saved_to_results
    return JSONResponse(content=payload)


@app.get("/api/report/latest")
async def download_latest_report():
    """Download the latest self-contained HTML prediction report."""
    with _report_lock:
        html_content = _latest_report["html"]
        filename = _latest_report["filename"] or "tomato_classification_report.html"

    if html_content is None:
        fallback = config.results_dir / "latest_classification_report.html"
        if fallback.is_file():
            html_content = fallback.read_text(encoding="utf-8")
            filename = fallback.name

    if html_content is None:
        raise HTTPException(
            status_code=404,
            detail="No classification report is available yet. Upload and analyze a leaf image first.",
        )

    return Response(
        content=html_content.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
