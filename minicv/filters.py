"""Image filtering techniques."""
import numpy as np
from .core import convolve2d, spatial_filter, pad
from .utils import _validate_image, _ensure_float


def mean_filter(img, ksize=3):
    """Box / mean filter.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    ksize : int
        Kernel size (odd).

    Returns
    -------
    np.ndarray
        Filtered image.
    """
    _validate_image(img)
    kernel = np.ones((ksize, ksize), dtype=np.float64) / (ksize * ksize)
    return spatial_filter(img, kernel)


def gaussian_kernel(ksize, sigma):
    """Generate Gaussian kernel.

    Parameters
    ----------
    ksize : int
        Kernel size (odd).
    sigma : float
        Standard deviation.

    Returns
    -------
    np.ndarray
        Normalized Gaussian kernel.
    """
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd")
    ax = np.arange(-ksize // 2 + 1, ksize // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def gaussian_filter(img, ksize=5, sigma=1.0):
    """Gaussian filter.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    ksize : int
        Kernel size.
    sigma : float
        Sigma.

    Returns
    -------
    np.ndarray
        Filtered image.
    """
    _validate_image(img)
    kernel = gaussian_kernel(ksize, sigma)
    return spatial_filter(img, kernel)


def median_filter(img, ksize=3):
    """Median filter. Uses looping over windows (justified for median).

    Parameters
    ----------
    img : np.ndarray
        Input image.
    ksize : int
        Kernel size.

    Returns
    -------
    np.ndarray
        Filtered image.
    """
    _validate_image(img)
    if img.ndim == 3:
        out = np.zeros_like(img)
        for c in range(img.shape[2]):
            out[:, :, c] = median_filter(img[:, :, c], ksize)
        return out
    pad_v = ksize // 2
    img_padded = pad(img, pad_v, pad_v, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(img_padded, (ksize, ksize))
    return np.median(windows, axis=(2, 3))


def threshold_global(img, thresh):
    """Global thresholding.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.
    thresh : float
        Threshold value.

    Returns
    -------
    np.ndarray
        Binary image.
    """
    _validate_image(img, allow_rgb=False)
    return (img > thresh).astype(np.uint8) * 255


def threshold_otsu(img):
    """Otsu thresholding.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    np.ndarray
        Binary image.
    """
    _validate_image(img, allow_rgb=False)
    img_uint8 = img.astype(np.uint8)
    hist, _ = np.histogram(img_uint8, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return np.zeros_like(img_uint8)

    current_max, threshold = 0, 0
    sum_total = np.dot(np.arange(256), hist)
    sum_bg, weight_bg = 0.0, 0.0

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between_var > current_max:
            current_max = between_var
            threshold = t

    return threshold_global(img, threshold)


def threshold_adaptive(img, ksize=11, C=2, method="mean"):
    """Adaptive thresholding.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.
    ksize : int
        Block size (odd).
    C : float
        Constant subtracted from mean.
    method : str
        'mean' or 'gaussian'.

    Returns
    -------
    np.ndarray
        Binary image.
    """
    _validate_image(img, allow_rgb=False)
    pad_v = ksize // 2
    img_padded = pad(img, pad_v, pad_v, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(img_padded, (ksize, ksize))
    if method == "mean":
        local = np.mean(windows, axis=(2, 3))
    elif method == "gaussian":
        gk = gaussian_kernel(ksize, sigma=ksize / 6.0)
        # Weighted mean via einsum
        local = np.tensordot(windows, gk, axes=([2, 3], [0, 1]))
    else:
        raise ValueError("method must be 'mean' or 'gaussian'")
    return (img > (local - C)).astype(np.uint8) * 255


def sobel_gradients(img):
    """Sobel gradients.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    dict
        {'Gx': ..., 'Gy': ..., 'magnitude': ..., 'direction': ...}
    """
    _validate_image(img, allow_rgb=False)
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    Gx = convolve2d(img.astype(np.float64), Kx)
    Gy = convolve2d(img.astype(np.float64), Ky)
    mag = np.sqrt(Gx**2 + Gy**2)
    direction = np.arctan2(Gy, Gx)
    return {"Gx": Gx, "Gy": Gy, "magnitude": mag, "direction": direction}


def bit_plane_slice(img, plane):
    """Bit-plane slicing.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.
    plane : int
        Bit plane 0-7.

    Returns
    -------
    np.ndarray
        Binary image of the bit plane.
    """
    _validate_image(img, allow_rgb=False)
    if not 0 <= plane <= 7:
        raise ValueError("plane must be in [0,7]")
    img_uint8 = img.astype(np.uint8)
    return ((img_uint8 >> plane) & 1) * 255


def histogram(img):
    """Compute grayscale histogram.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    np.ndarray
        Histogram of 256 bins.
    """
    _validate_image(img, allow_rgb=False)
    return np.histogram(img, bins=256, range=(0, 256))[0]


def histogram_equalization(img):
    """Histogram equalization.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    np.ndarray
        Equalized image, uint8.
    """
    _validate_image(img, allow_rgb=False)
    img_uint8 = img.astype(np.uint8)
    hist, _ = np.histogram(img_uint8, 256, (0, 256))
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0
    total = img_uint8.size
    denom = total - cdf_min
    if denom <= 0:
        return img_uint8
    lut = np.round((cdf - cdf_min) / denom * 255).clip(0, 255).astype(np.uint8)
    return lut[img_uint8]


def laplacian_filter(img):
    """Laplacian edge detection.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    np.ndarray
        Filtered image.
    """
    _validate_image(img, allow_rgb=False)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve2d(img.astype(np.float64), kernel)


def unsharp_mask(img, ksize=5, sigma=1.0, amount=1.0):
    """Unsharp masking.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    ksize, sigma : int, float
        Gaussian blur parameters.
    amount : float
        Sharpening strength.

    Returns
    -------
    np.ndarray
        Sharpened image.
    """
    _validate_image(img)
    blurred = gaussian_filter(img, ksize, sigma)
    sharpened = img.astype(np.float64) + amount * (img.astype(np.float64) - blurred.astype(np.float64))
    return np.clip(sharpened, 0, 255).astype(np.uint8) if img.dtype == np.uint8 else np.clip(sharpened, 0, 1)
