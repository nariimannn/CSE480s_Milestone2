"""Core operations: normalization, clipping, padding, convolution."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .utils import _validate_image, _ensure_float


def normalize(img, mode="minmax"):
    """Normalize image.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    mode : str
        'minmax' -> [0,1], 'zscore' -> zero mean unit variance, 'max' -> divide by max.

    Returns
    -------
    np.ndarray
        Normalized image.
    """
    _validate_image(img)
    img = img.astype(np.float64)
    if mode == "minmax":
        mn, mx = img.min(), img.max()
        if mx - mn < 1e-12:
            return np.zeros_like(img)
        return (img - mn) / (mx - mn)
    elif mode == "zscore":
        mu, std = img.mean(), img.std()
        if std < 1e-12:
            return np.zeros_like(img)
        return (img - mu) / std
    elif mode == "max":
        mx = img.max()
        if mx < 1e-12:
            return np.zeros_like(img)
        return img / mx
    else:
        raise ValueError(f"Unknown mode: {mode}")


def clip_pixels(img, low=0, high=255):
    """Clip pixel values.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    low, high : float
        Bounds.

    Returns
    -------
    np.ndarray
        Clipped image.
    """
    _validate_image(img)
    return np.clip(img, low, high)


def pad(img, pad_h, pad_w, mode="constant", constant_value=0):
    """Pad image.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    pad_h, pad_w : int
        Padding for height and width (symmetric).
    mode : str
        'constant', 'edge', 'reflect'.
    constant_value : float
        Value for constant padding.

    Returns
    -------
    np.ndarray
        Padded image.
    """
    _validate_image(img)
    if img.ndim == 2:
        return np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode=mode if mode != "constant" else "constant", constant_values=constant_value)
    else:
        return np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode=mode if mode != "constant" else "constant", constant_values=constant_value)


def convolve2d(img, kernel):
    """True 2-D convolution for grayscale images.

    Parameters
    ----------
    img : np.ndarray
        2-D grayscale image.
    kernel : np.ndarray
        2-D kernel (odd sizes).

    Returns
    -------
    np.ndarray
        Convolved image.
    """
    if img.ndim != 2:
        raise ValueError("convolve2d expects 2-D grayscale image")
    if kernel.ndim != 2:
        raise ValueError("kernel must be 2-D")
    kH, kW = kernel.shape
    if kH % 2 == 0 or kW % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    if not np.issubdtype(kernel.dtype, np.number):
        raise TypeError("kernel must be numeric")

    pad_h, pad_w = kH // 2, kW // 2
    img_padded = pad(img, pad_h, pad_w, mode="constant", constant_value=0)

    # Flip kernel for true convolution
    kernel_flipped = np.flipud(np.fliplr(kernel))

    windows = sliding_window_view(img_padded, (kH, kW))
    out = np.tensordot(windows, kernel_flipped, axes=([2, 3], [0, 1]))
    return out


def spatial_filter(img, kernel):
    """Apply convolution-based spatial filter.

    For RGB, applies per-channel.

    Parameters
    ----------
    img : np.ndarray
        Grayscale or RGB image.
    kernel : np.ndarray
        2-D kernel.

    Returns
    -------
    np.ndarray
        Filtered image.
    """
    _validate_image(img)
    if img.ndim == 2:
        return convolve2d(img, kernel)
    else:
        out = np.zeros_like(img, dtype=np.float64)
        for c in range(img.shape[2]):
            out[:, :, c] = convolve2d(img[:, :, c], kernel)
        return out
