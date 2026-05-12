"""Shared validation & dtype helpers."""
import numpy as np


def _validate_image(img, allow_rgb=True, allow_gray=True, name="img"):
    """Validate image array type and shape."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be a NumPy ndarray, got {type(img).__name__}")
    if img.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2-D (grayscale) or 3-D (RGB), got shape {img.shape}")
    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise ValueError(f"{name} last dimension must be 3 (RGB) or 4 (RGBA), got {img.shape[2]}")
    if img.ndim == 2 and not allow_gray:
        raise ValueError(f"{name} must be RGB, got grayscale")
    if img.ndim == 3 and not allow_rgb:
        raise ValueError(f"{name} must be grayscale, got RGB")


def _ensure_float(img):
    """Convert image to float64 in [0,1] or keep as-is if already float."""
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0
    return img.astype(np.float64)


def _ensure_uint8(img):
    """Clip and convert to uint8."""
    return np.clip(img * 255.0, 0, 255).astype(np.uint8) if img.dtype.kind == 'f' else np.clip(img, 0, 255).astype(np.uint8)
