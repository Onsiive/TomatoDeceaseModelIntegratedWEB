"""Image validation and preprocessing matching original CNN training configuration.

Pipeline:
1. Validate format (JPG/JPEG/PNG/WEBP) and size limit.
2. Decode image and apply EXIF orientation correction.
3. Convert color mode to RGB (3 channels).
4. Resize to 128 x 128.
5. Cast to float32 and normalize pixel values to [0.0, 1.0] by dividing by 255.0.
6. Add batch dimension to produce shape (1, 128, 128, 3).
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import INPUT_IMAGE_SIZE, MAX_UPLOAD_BYTES, SUPPORTED_IMAGE_EXTENSIONS


ALLOWED_PIL_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an uploaded or discovered image cannot be safely processed."""


@dataclass(frozen=True)
class PreprocessedImage:
    """Container holding the model-ready tensor and factual image metadata."""

    batch_tensor: np.ndarray
    original_width: int
    original_height: int
    original_format: str
    original_mode: str
    file_size_bytes: int
    sha256_short: str
    preview_data_url: str


def _make_preview_data_url(image: Image.Image, max_side: int = 960) -> str:
    """Create a clean JPEG data URL for self-contained HTML reports."""
    preview = image.copy()
    if max(preview.size) > max_side:
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=88, optimize=True)
    import base64

    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def preprocess_image_bytes(
    image_bytes: bytes,
    filename: str = "upload",
    target_size: Tuple[int, int] = INPUT_IMAGE_SIZE,
    max_bytes: int = MAX_UPLOAD_BYTES,
    include_preview_data_url: bool = False,
) -> PreprocessedImage:
    """Validate, EXIF-transpose, RGB-convert, resize, normalize, and batch image bytes."""
    if not image_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(image_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image file exceeds the maximum allowed size of {max_mb:.1f} MB."
        )

    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(ext.lstrip(".").upper() for ext in SUPPORTED_IMAGE_EXTENSIONS)
        raise ImageValidationError(
            f"Unsupported file extension '{suffix}'. Allowed formats: {allowed}."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            detected_format = (raw_img.format or "").upper()
            if detected_format not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{detected_format or 'unknown'}'. "
                    "Please upload a JPG, JPEG, PNG, or WEBP image."
                )

            # Force decode to catch truncated/corrupted payloads before inference
            raw_img.load()
            original_mode = raw_img.mode

            # Apply EXIF orientation so rotated mobile photos are upright
            oriented_img = ImageOps.exif_transpose(raw_img)
            rgb_img = oriented_img.convert("RGB")
            orig_w, orig_h = rgb_img.size

            if orig_w <= 0 or orig_h <= 0:
                raise ImageValidationError("Image has invalid dimensions.")

            # Resize to exact model input resolution (128 x 128)
            resized_img = rgb_img.resize(target_size, Image.Resampling.BILINEAR)

            # Convert to float32 and scale to [0.0, 1.0]
            array = np.asarray(resized_img, dtype=np.float32) / np.float32(255.0)

            # Add batch dimension -> (1, 128, 128, 3)
            batch_tensor = np.expand_dims(array, axis=0)

            preview_url = (
                _make_preview_data_url(rgb_img) if include_preview_data_url else ""
            )

    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            f"Could not decode '{filename}' as a valid image file: {exc}"
        ) from exc

    sha_short = hashlib.sha256(image_bytes).hexdigest()[:12]

    return PreprocessedImage(
        batch_tensor=batch_tensor,
        original_width=orig_w,
        original_height=orig_h,
        original_format=detected_format,
        original_mode=original_mode,
        file_size_bytes=len(image_bytes),
        sha256_short=sha_short,
        preview_data_url=preview_url,
    )


def preprocess_image_path(
    image_path: Path,
    target_size: Tuple[int, int] = INPUT_IMAGE_SIZE,
    max_bytes: int = MAX_UPLOAD_BYTES,
    include_preview_data_url: bool = True,
) -> PreprocessedImage:
    """Read an image file from disk and run the standard preprocessing pipeline."""
    if not image_path.is_file():
        raise ImageValidationError(f"Image file not found: {image_path}")

    return preprocess_image_bytes(
        image_bytes=image_path.read_bytes(),
        filename=image_path.name,
        target_size=target_size,
        max_bytes=max_bytes,
        include_preview_data_url=include_preview_data_url,
    )
