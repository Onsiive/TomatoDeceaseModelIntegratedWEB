"""Read-only CNN model loader, class mapping parser, and inference engine.

Design guarantees:
- Strictly read-only: never trains, compiles, or modifies cnn_model.keras.
- Preserves exact class order from class_indices.json across supported JSON schemas.
- Supports Keras 3.16.0 natively AND older Keras 3.x releases via an in-memory /
  temporary-copy config compatibility loader that strips Keras 3.16-only keys
  (such as `input_axes`, `output_axes` on initializers and `quantization_config`
  on Dense layers) without altering any saved weight tensor.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import INPUT_IMAGE_SIZE
from .disease_catalog import get_disease_info
from .preprocessing import PreprocessedImage, preprocess_image_bytes, preprocess_image_path


# Keys introduced in newer Keras 3.x (e.g., 3.16.0) that older Keras 3.x releases reject
_INITIALIZER_UNSUPPORTED_KEYS = {"input_axes", "output_axes"}
_LAYER_UNSUPPORTED_KEYS_IF_NONE = {"quantization_config"}


def load_class_mapping(json_path: Path) -> List[str]:
    """Load class names ordered by numeric index from class_indices.json.

    Supported formats:
    - {"class_indices": {"Label": 0, ...}}
    - {"Label": 0, ...}
    - {"0": "Label", ...}
    - ["Label0", "Label1", ...]
    - {"classes": [...]} / {"labels": [...]}
    - {"idx_to_class": {"0": "Label", ...}}
    """
    if not json_path.is_file():
        raise FileNotFoundError(f"Class mapping file not found: {json_path}")

    raw = json.loads(json_path.read_text(encoding="utf-8"))

    # Unwrap common wrapper keys while keeping original structure intact
    if isinstance(raw, dict):
        if "class_indices" in raw and isinstance(raw["class_indices"], (dict, list)):
            raw = raw["class_indices"]
        elif "idx_to_class" in raw and isinstance(raw["idx_to_class"], dict):
            raw = raw["idx_to_class"]
        elif "classes" in raw and isinstance(raw["classes"], list):
            raw = raw["classes"]
        elif "labels" in raw and isinstance(raw["labels"], list):
            raw = raw["labels"]

    if isinstance(raw, list):
        if not raw:
            raise ValueError("class_indices.json list is empty.")
        return [str(item) for item in raw]

    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "Unsupported class_indices.json format. Expected a dict or non-empty list."
        )

    # Format A: {"Label": int_index}
    if all(isinstance(v, int) and not isinstance(v, bool) for v in raw.values()):
        pairs = sorted(((int(idx), str(label)) for label, idx in raw.items()), key=lambda x: x[0])
        indices = [idx for idx, _ in pairs]
        if indices != list(range(len(pairs))):
            raise ValueError(
                f"Class indices must be contiguous starting at 0, got: {indices}"
            )
        return [label for _, label in pairs]

    # Format B: {"0": "Label"} (index as string key)
    def _is_int_key(k: Any) -> bool:
        try:
            int(str(k))
            return True
        except (TypeError, ValueError):
            return False

    if all(_is_int_key(k) and isinstance(v, str) for k, v in raw.items()):
        pairs = sorted(((int(str(k)), v) for k, v in raw.items()), key=lambda x: x[0])
        indices = [idx for idx, _ in pairs]
        if indices != list(range(len(pairs))):
            raise ValueError(
                f"Class indices must be contiguous starting at 0, got: {indices}"
            )
        return [label for _, label in pairs]

    raise ValueError(
        "Unrecognized class_indices.json structure. Supported: "
        '{"class_indices": {"Label": idx}}, {"Label": idx}, {"0": "Label"}, or ["Label", ...].'
    )


def sanitize_keras_config(obj: Any, stripped_keys: Optional[set] = None) -> Tuple[Any, List[str]]:
    """Return a deep copy of a Keras config dict with newer-version-only keys removed.

    Only strips keys known to be rejected by older Keras 3.x releases:
    - `input_axes` / `output_axes` inside initializer configs (e.g., GlorotUniform)
    - `quantization_config` when set to None on layers (e.g., Dense)
    """
    removed: set = stripped_keys if stripped_keys is not None else set()

    if isinstance(obj, dict):
        class_name = str(obj.get("class_name", ""))
        module_name = str(obj.get("module", ""))
        is_initializer = "initializers" in module_name or class_name in {
            "GlorotUniform",
            "GlorotNormal",
            "HeUniform",
            "HeNormal",
            "LecunUniform",
            "LecunNormal",
            "Orthogonal",
            "RandomNormal",
            "RandomUniform",
            "TruncatedNormal",
            "VarianceScaling",
        }

        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if k == "config" and isinstance(v, dict):
                sub_cfg: Dict[str, Any] = {}
                for ck, cv in v.items():
                    if is_initializer and ck in _INITIALIZER_UNSUPPORTED_KEYS:
                        removed.add(f"{class_name}.{ck}")
                        continue
                    if ck in _LAYER_UNSUPPORTED_KEYS_IF_NONE and cv is None:
                        removed.add(f"{class_name}.{ck}")
                        continue
                    if ck in _INITIALIZER_UNSUPPORTED_KEYS and cv is None:
                        removed.add(f"{class_name}.{ck}")
                        continue
                    sanitized_cv, _ = sanitize_keras_config(cv, removed)
                    sub_cfg[ck] = sanitized_cv
                cleaned[k] = sub_cfg
            else:
                sanitized_v, _ = sanitize_keras_config(v, removed)
                cleaned[k] = sanitized_v
        return cleaned, sorted(removed)

    if isinstance(obj, list):
        return [sanitize_keras_config(item, removed)[0] for item in obj], sorted(removed)

    return copy.deepcopy(obj), sorted(removed)


def read_keras_archive_metadata(model_path: Path) -> Dict[str, Any]:
    """Read metadata.json and high-level config.json info without modifying the archive."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with zipfile.ZipFile(model_path, "r") as zf:
        names = set(zf.namelist())
        meta = json.loads(zf.read("metadata.json").decode("utf-8")) if "metadata.json" in names else {}
        cfg = json.loads(zf.read("config.json").decode("utf-8")) if "config.json" in names else {}

    inner_cfg = cfg.get("config", {}) if isinstance(cfg, dict) else {}
    layers = inner_cfg.get("layers", []) if isinstance(inner_cfg, dict) else []

    conv_filters: List[int] = []
    for layer in layers:
        if layer.get("class_name") == "Conv2D":
            filters = layer.get("config", {}).get("filters")
            if isinstance(filters, int):
                conv_filters.append(filters)

    return {
        "saved_keras_version": meta.get("keras_version", "unknown"),
        "date_saved": meta.get("date_saved", "unknown"),
        "model_class": cfg.get("class_name", "unknown"),
        "model_name": inner_cfg.get("name", "unknown"),
        "config_layer_count": len(layers),
        "conv_filters": conv_filters,
        "archive_members": sorted(names),
        "file_size_bytes": model_path.stat().st_size,
    }


def _import_keras() -> Tuple[Any, str]:
    """Import Keras 3 cleanly (prefer standalone `keras`, fall back to `tensorflow.keras`)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import keras  # type: ignore

        return keras, str(getattr(keras, "__version__", "unknown"))
    except Exception:
        from tensorflow import keras  # type: ignore

        return keras, str(getattr(keras, "__version__", "unknown"))


def _load_model_with_compat(model_path: Path) -> Tuple[Any, str, List[str], str]:
    """Load a `.keras` model strictly read-only with Keras 3.x backward compatibility.

    Returns:
        (model, loader_mode, sanitized_keys, runtime_keras_version)
    """
    keras, runtime_keras_version = _import_keras()

    # Strategy 1: Native read-only load (works cleanly on Keras >= 3.16.0)
    try:
        model = keras.models.load_model(str(model_path), compile=False)
        return model, "native_keras_readonly", [], runtime_keras_version
    except Exception as native_exc:
        first_error = native_exc

    # Strategy 2: Read-only archive extraction -> sanitize config.json in memory ->
    # write sanitized copy into a temporary .keras archive with byte-for-byte identical weights
    try:
        with zipfile.ZipFile(model_path, "r") as src_zip:
            if "config.json" not in src_zip.namelist() or "model.weights.h5" not in src_zip.namelist():
                raise ValueError("Archive is missing config.json or model.weights.h5.")

            raw_cfg = json.loads(src_zip.read("config.json").decode("utf-8"))
            sanitized_cfg, removed_keys = sanitize_keras_config(raw_cfg)
            weights_bytes = src_zip.read("model.weights.h5")
            meta_bytes = (
                src_zip.read("metadata.json")
                if "metadata.json" in src_zip.namelist()
                else None
            )

        with tempfile.TemporaryDirectory(prefix="tomato_keras_compat_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_keras = tmp_path / "model_compat.keras"
            with zipfile.ZipFile(tmp_keras, "w", compression=zipfile.ZIP_STORED) as dst_zip:
                if meta_bytes is not None:
                    dst_zip.writestr("metadata.json", meta_bytes)
                dst_zip.writestr("config.json", json.dumps(sanitized_cfg))
                dst_zip.writestr("model.weights.h5", weights_bytes)

            try:
                model = keras.models.load_model(str(tmp_keras), compile=False)
                return model, "compat_archive_readonly", removed_keys, runtime_keras_version
            except Exception:
                # Strategy 3: Deserialize architecture directly and load unmodified weights.h5
                tmp_weights = tmp_path / "model.weights.h5"
                tmp_weights.write_bytes(weights_bytes)
                model = keras.saving.deserialize_keras_object(sanitized_cfg)
                model.load_weights(str(tmp_weights))
                return model, "compat_deserialize_readonly", removed_keys, runtime_keras_version

    except Exception as compat_exc:
        raise RuntimeError(
            "Failed to load cnn_model.keras using both native and read-only compatibility loaders. "
            f"Native error: {first_error!r}. Compatibility error: {compat_exc!r}."
        ) from compat_exc


@dataclass
class PredictionResult:
    """Structured single-image prediction result containing only real inference output."""

    predicted_label: str
    predicted_index: int
    confidence: float
    confidence_percent: float
    probabilities: List[Dict[str, Any]]
    disease_info: Dict[str, Any]
    inference_ms: float
    filename: str
    image_metadata: Dict[str, Any]
    preview_data_url: str = ""

    def to_api_dict(self, include_preview: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "predicted_label": self.predicted_label,
            "predicted_index": self.predicted_index,
            "confidence": round(self.confidence, 6),
            "confidence_percent": round(self.confidence_percent, 2),
            "probabilities": self.probabilities,
            "disease_info": self.disease_info,
            "inference_ms": round(self.inference_ms, 2),
            "filename": self.filename,
            "image_metadata": self.image_metadata,
        }
        if include_preview and self.preview_data_url:
            payload["preview_data_url"] = self.preview_data_url
        return payload


class TomatoDiseasePredictor:
    """Thread-safe, read-only CNN predictor for tomato leaf disease classification."""

    def __init__(
        self,
        model_path: Path,
        class_indices_path: Path,
        input_size: Tuple[int, int] = INPUT_IMAGE_SIZE,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.class_indices_path = Path(class_indices_path).resolve()
        self.input_size = input_size

        self._lock = threading.Lock()
        self._model: Any = None
        self._class_names: List[str] = []
        self._loader_mode: str = "unloaded"
        self._sanitized_keys: List[str] = []
        self._runtime_keras_version: str = "unknown"
        self._archive_meta: Dict[str, Any] = {}
        self._model_summary_info: Dict[str, Any] = {}
        self._load_error: Optional[str] = None
        self._loaded_at: Optional[float] = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None and bool(self._class_names)

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def class_names(self) -> List[str]:
        return list(self._class_names)

    def load(self) -> None:
        """Load class indices and Keras model in strictly read-only mode."""
        with self._lock:
            if self.is_ready:
                return
            try:
                self._archive_meta = read_keras_archive_metadata(self.model_path)
                self._class_names = load_class_mapping(self.class_indices_path)

                model, loader_mode, sanitized_keys, runtime_ver = _load_model_with_compat(
                    self.model_path
                )

                # Inspect and validate model input/output shapes against mapping
                output_shape = getattr(model, "output_shape", None)
                if isinstance(output_shape, tuple) and output_shape[-1] is not None:
                    num_outputs = int(output_shape[-1])
                    if num_outputs != len(self._class_names):
                        raise ValueError(
                            f"Model output units ({num_outputs}) do not match "
                            f"class_indices count ({len(self._class_names)})."
                        )

                self._model = model
                self._loader_mode = loader_mode
                self._sanitized_keys = sanitized_keys
                self._runtime_keras_version = runtime_ver
                self._model_summary_info = self._extract_model_info(model)
                self._loaded_at = time.time()
                self._load_error = None
            except Exception as exc:
                self._model = None
                self._load_error = str(exc)
                raise

    def _extract_model_info(self, model: Any) -> Dict[str, Any]:
        """Extract exact architectural facts directly from the loaded model instance."""
        layers_info: List[Dict[str, Any]] = []
        for idx, layer in enumerate(model.layers):
            cfg = {}
            try:
                cfg = layer.get_config()
            except Exception:
                pass

            out_shape: Any = None
            try:
                out_shape = str(layer.output.shape)
            except Exception:
                try:
                    out_shape = str(layer.output_shape)
                except Exception:
                    out_shape = "unknown"

            try:
                param_count = int(layer.count_params())
            except Exception:
                param_count = 0

            layers_info.append(
                {
                    "index": idx,
                    "name": getattr(layer, "name", f"layer_{idx}"),
                    "class_name": layer.__class__.__name__,
                    "output_shape": out_shape,
                    "params": param_count,
                    "filters": cfg.get("filters"),
                    "kernel_size": cfg.get("kernel_size"),
                    "pool_size": cfg.get("pool_size"),
                    "units": cfg.get("units"),
                    "rate": cfg.get("rate"),
                    "activation": cfg.get("activation"),
                }
            )

        try:
            total_params = int(model.count_params())
        except Exception:
            total_params = sum(int(l["params"]) for l in layers_info)

        # InputLayer is sometimes implicit in Sequential.layers in Keras 3
        has_input_layer = any(l["class_name"] == "InputLayer" for l in layers_info)
        input_shape_str = str(getattr(model, "input_shape", "(None, 128, 128, 3)"))
        output_shape_str = str(getattr(model, "output_shape", f"(None, {len(self._class_names)})"))

        return {
            "name": getattr(model, "name", self._archive_meta.get("model_name", "cnn_tomat")),
            "architecture_type": model.__class__.__name__,
            "input_shape": input_shape_str,
            "output_shape": output_shape_str,
            "input_dtype": str(getattr(model, "dtype", "float32")),
            "total_params": total_params,
            "layer_count_runtime": len(layers_info),
            "layer_count_config": self._archive_meta.get("config_layer_count", len(layers_info) + (0 if has_input_layer else 1)),
            "conv_filters": self._archive_meta.get("conv_filters", []),
            "num_classes": len(self._class_names),
            "saved_keras_version": self._archive_meta.get("saved_keras_version", "unknown"),
            "runtime_keras_version": self._runtime_keras_version,
            "date_saved": self._archive_meta.get("date_saved", "unknown"),
            "model_file_size_bytes": self._archive_meta.get("file_size_bytes", 0),
            "loader_mode": self._loader_mode,
            "sanitized_compat_keys": self._sanitized_keys,
            "read_only": True,
            "compiled": False,
            "layers": layers_info,
        }

    def get_model_info(self, include_layers: bool = True) -> Dict[str, Any]:
        """Return factual metadata for the loaded model."""
        if not self.is_ready:
            return {
                "loaded": False,
                "error": self._load_error,
                "model_path": str(self.model_path),
                "class_indices_path": str(self.class_indices_path),
            }
        info = dict(self._model_summary_info)
        info["loaded"] = True
        info["class_names"] = list(self._class_names)
        if not include_layers:
            info.pop("layers", None)
        return info

    def _run_inference(
        self,
        preprocessed: PreprocessedImage,
        filename: str,
        include_preview: bool = False,
    ) -> PredictionResult:
        if not self.is_ready:
            raise RuntimeError("Model is not loaded.")

        tensor = preprocessed.batch_tensor
        with self._lock:
            start = time.perf_counter()
            raw_preds = self._model(tensor, training=False)
            probs_arr = np.asarray(raw_preds, dtype=np.float32).reshape(-1)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

        if probs_arr.shape[0] != len(self._class_names):
            raise RuntimeError(
                f"Unexpected prediction vector length {probs_arr.shape[0]}; "
                f"expected {len(self._class_names)}."
            )

        # Normalize strictly only if float drift is noticed; softmax already sums to ~1
        prob_sum = float(np.sum(probs_arr))
        if not np.isfinite(prob_sum) or prob_sum <= 0.0:
            raise RuntimeError("Model returned non-finite or zero probability distribution.")

        pred_idx = int(np.argmax(probs_arr))
        pred_label = self._class_names[pred_idx]
        pred_conf = float(probs_arr[pred_idx])

        distribution: List[Dict[str, Any]] = []
        for idx, (label, prob) in enumerate(zip(self._class_names, probs_arr.tolist())):
            info = get_disease_info(label)
            distribution.append(
                {
                    "index": idx,
                    "label": label,
                    "display_name": info["display_name"],
                    "category": info["category"],
                    "is_healthy": info["is_healthy"],
                    "probability": round(float(prob), 6),
                    "percentage": round(float(prob) * 100.0, 2),
                }
            )
        distribution.sort(key=lambda item: item["probability"], reverse=True)

        image_meta = {
            "filename": filename,
            "original_size": f"{preprocessed.original_width} × {preprocessed.original_height} px",
            "original_format": preprocessed.original_format,
            "original_mode": preprocessed.original_mode,
            "file_size_bytes": preprocessed.file_size_bytes,
            "processed_shape": str(tuple(int(d) for d in tensor.shape)),
            "processed_dtype": str(tensor.dtype),
            "pixel_range": f"[{float(tensor.min()):.4f}, {float(tensor.max()):.4f}]",
            "sha256_short": preprocessed.sha256_short,
        }

        return PredictionResult(
            predicted_label=pred_label,
            predicted_index=pred_idx,
            confidence=pred_conf,
            confidence_percent=pred_conf * 100.0,
            probabilities=distribution,
            disease_info=get_disease_info(pred_label),
            inference_ms=elapsed_ms,
            filename=filename,
            image_metadata=image_meta,
            preview_data_url=preprocessed.preview_data_url if include_preview else "",
        )

    def predict_bytes(
        self,
        image_bytes: bytes,
        filename: str = "uploaded_leaf",
        include_preview_data_url: bool = True,
    ) -> PredictionResult:
        """Validate, preprocess, and classify uploaded image bytes."""
        preprocessed = preprocess_image_bytes(
            image_bytes=image_bytes,
            filename=filename,
            target_size=self.input_size,
            include_preview_data_url=include_preview_data_url,
        )
        return self._run_inference(
            preprocessed=preprocessed,
            filename=filename,
            include_preview=include_preview_data_url,
        )

    def predict_path(
        self,
        image_path: Path,
        include_preview_data_url: bool = True,
    ) -> PredictionResult:
        """Validate, preprocess, and classify an image file on disk."""
        preprocessed = preprocess_image_path(
            image_path=image_path,
            target_size=self.input_size,
            include_preview_data_url=include_preview_data_url,
        )
        return self._run_inference(
            preprocessed=preprocessed,
            filename=image_path.name,
            include_preview=include_preview_data_url,
        )
