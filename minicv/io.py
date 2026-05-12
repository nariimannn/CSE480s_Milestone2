"""Image I/O and color conversions."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
from .utils import _validate_image


def read_image(path):
    """Load image from disk into a NumPy array.

    Parameters
    ----------
    path : str
        File path.

    Returns
    -------
    np.ndarray
        Image array (H, W) grayscale or (H, W, 3) RGB, dtype uint8.
    """
    img = mpimg.imread(path)
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    return img


def export_image(img, path):
    """Export image to disk.

    Parameters
    ----------
    img : np.ndarray
        Image array, uint8 or float.
    path : str
        Output file path (extension determines format).
    """
    _validate_image(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8) if img.max() > 1 else np.clip(img * 255, 0, 255).astype(np.uint8)
    plt.imsave(path, img, cmap='gray' if img.ndim == 2 else None)


def to_grayscale(img):
    """Convert RGB to grayscale using standard luminance weights.

    Parameters
    ----------
    img : np.ndarray
        RGB image (H, W, 3).

    Returns
    -------
    np.ndarray
        Grayscale image (H, W), dtype same as input.
    """
    _validate_image(img, allow_gray=False)
    weights = np.array([0.299, 0.587, 0.114], dtype=img.dtype if img.dtype.kind != 'f' else np.float64)
    if img.dtype.kind == 'f':
        weights = weights.astype(np.float64)
    gray = img[:, :, 0] * weights[0] + img[:, :, 1] * weights[1] + img[:, :, 2] * weights[2]
    return gray


def to_rgb(img):
    """Convert grayscale to RGB by replicating channels.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image (H, W).

    Returns
    -------
    np.ndarray
        RGB image (H, W, 3).
    """
    _validate_image(img, allow_rgb=False)
    return np.stack([img, img, img], axis=-1)
