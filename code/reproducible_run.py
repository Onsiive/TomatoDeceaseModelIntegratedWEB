"""Non-interactive Code Ocean Reproducible Run entrypoint.

Tasks:
1. Resolve Code Ocean (/Models, /data, /results) or local project paths automatically.
2. Verify `cnn_model.keras` and `class_indices.json` in read-only mode (with Keras 3.x compat loader).
3. Scan `data/` for any user-supplied images (JPG/JPEG/PNG/WEBP). Never uses demo samples.
4. Run real CNN batch inference on discovered images (if any).
5. Write self-contained `results/classification_report.html` and `results/summary.json`.
6. Exit cleanly with status code 0 (or non-zero if model/mapping verification fails).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import SUPPORTED_IMAGE_EXTENSIONS, get_config  # noqa: E402
from core.html_exporter import generate_batch_report_html  # noqa: E402
from core.predictor import PredictionResult, TomatoDiseasePredictor  # noqa: E402


def discover_images(data_dir: Path) -> List[Path]:
    """Return sorted user-supplied image files inside data_dir."""
    if not data_dir.is_dir():
        return []
    images = [
        p
        for p in sorted(data_dir.rglob("*"))
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return images


def main() -> int:
    config = get_config()
    config.results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Tomato Leaf Disease Classification — Reproducible Run ===")
    print(f"Models dir  : {config.model_dir} ({config.model_dir_source})")
    print(f"Data dir    : {config.data_dir} ({config.data_dir_source})")
    print(f"Results dir : {config.results_dir} ({config.results_dir_source})")

    predictor = TomatoDiseasePredictor(
        model_path=config.model_path,
        class_indices_path=config.class_indices_path,
        input_size=config.input_size,
    )

    try:
        predictor.load()
    except Exception as exc:
        print(f"[ERROR] Failed to verify/load model: {exc}", file=sys.stderr)
        return 1

    model_info = predictor.get_model_info(include_layers=False)
    print(
        f"[OK] Model verified read-only: {model_info.get('name')} | "
        f"layers(config)={model_info.get('layer_count_config')} | "
        f"params={model_info.get('total_params')} | "
        f"classes={model_info.get('num_classes')} | "
        f"loader={model_info.get('loader_mode')} | "
        f"keras={model_info.get('runtime_keras_version')}"
    )
    if model_info.get("sanitized_compat_keys"):
        print(f"[INFO] Compatibility keys sanitized in-memory: {model_info['sanitized_compat_keys']}")

    image_paths = discover_images(config.data_dir)
    print(f"[INFO] Found {len(image_paths)} user image(s) in {config.data_dir}")

    predictions: List[PredictionResult] = []
    errors: List[Dict[str, str]] = []

    for img_path in image_paths:
        try:
            res = predictor.predict_path(img_path, include_preview_data_url=True)
            predictions.append(res)
            print(
                f"  -> {img_path.name}: {res.predicted_label} "
                f"(#{res.predicted_index}, {res.confidence_percent:.2f}%, {res.inference_ms:.1f} ms)"
            )
        except Exception as exc:
            errors.append({"filename": img_path.name, "error": str(exc)})
            print(f"  [SKIP] {img_path.name}: {exc}", file=sys.stderr)

    # Generate standalone HTML report
    report_html = generate_batch_report_html(
        predictions=predictions,
        errors=errors,
        model_info=model_info,
        data_dir=str(config.data_dir),
        class_names=predictor.class_names,
    )
    report_path = config.results_dir / "classification_report.html"
    report_path.write_text(report_html, encoding="utf-8")

    # Write factual machine-readable summary JSON
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "reproducible_run",
        "model_verified": True,
        "read_only": True,
        "model_info": model_info,
        "class_names": predictor.class_names,
        "images_discovered": len(image_paths),
        "images_classified": len(predictions),
        "images_skipped": len(errors),
        "predictions": [p.to_api_dict(include_preview=False) for p in predictions],
        "errors": errors,
        "report_path": str(report_path),
    }
    summary_path = config.results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[OK] Saved HTML report : {report_path}")
    print(f"[OK] Saved JSON summary: {summary_path}")
    print("=== Reproducible Run Completed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
