"""Geometric transformations."""
import numpy as np
from .utils import _validate_image


def resize(img, new_h, new_w, method="bilinear"):
    """Resize image.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    new_h, new_w : int
        Target dimensions.
    method : str
        'nearest' or 'bilinear'.

    Returns
    -------
    np.ndarray
        Resized image.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    if img.ndim == 2:
        out = np.zeros((new_h, new_w), dtype=img.dtype)
    else:
        out = np.zeros((new_h, new_w, img.shape[2]), dtype=img.dtype)

    if method == "nearest":
        row_scale = H / new_h
        col_scale = W / new_w
        for i in range(new_h):
            for j in range(new_w):
                src_i = min(int(i * row_scale), H - 1)
                src_j = min(int(j * col_scale), W - 1)
                out[i, j] = img[src_i, src_j]
    elif method == "bilinear":
        img_f = img.astype(np.float64)
        for i in range(new_h):
            for j in range(new_w):
                src_y = i * (H - 1) / max(new_h - 1, 1)
                src_x = j * (W - 1) / max(new_w - 1, 1)
                y0, x0 = int(np.floor(src_y)), int(np.floor(src_x))
                y1, x1 = min(y0 + 1, H - 1), min(x0 + 1, W - 1)
                dy, dx = src_y - y0, src_x - x0
                if img.ndim == 2:
                    out[i, j] = (1 - dx) * (1 - dy) * img_f[y0, x0] + dx * (1 - dy) * img_f[y0, x1] +                                 (1 - dx) * dy * img_f[y1, x0] + dx * dy * img_f[y1, x1]
                else:
                    for c in range(img.shape[2]):
                        out[i, j, c] = (1 - dx) * (1 - dy) * img_f[y0, x0, c] + dx * (1 - dy) * img_f[y0, x1, c] +                                        (1 - dx) * dy * img_f[y1, x0, c] + dx * dy * img_f[y1, x1, c]
        if img.dtype == np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
    else:
        raise ValueError("method must be 'nearest' or 'bilinear'")
    return out


def rotate(img, angle, method="bilinear"):
    """Rotate image about its center.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    angle : float
        Angle in degrees (counter-clockwise).
    method : str
        'nearest' or 'bilinear'.

    Returns
    -------
    np.ndarray
        Rotated image.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    cx, cy = W / 2 - 0.5, H / 2 - 0.5
    theta = np.deg2rad(angle)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    if img.ndim == 2:
        out = np.zeros((H, W), dtype=img.dtype)
    else:
        out = np.zeros((H, W, img.shape[2]), dtype=img.dtype)

    img_f = img.astype(np.float64)
    for y in range(H):
        for x in range(W):
            src_x = cos_t * (x - cx) + sin_t * (y - cy) + cx
            src_y = -sin_t * (x - cx) + cos_t * (y - cy) + cy
            if method == "nearest":
                sx, sy = int(round(src_x)), int(round(src_y))
                if 0 <= sx < W and 0 <= sy < H:
                    out[y, x] = img[sy, sx]
            elif method == "bilinear":
                x0, y0 = int(np.floor(src_x)), int(np.floor(src_y))
                x1, y1 = x0 + 1, y0 + 1
                if x0 >= 0 and y0 >= 0 and x1 < W and y1 < H:
                    dx, dy = src_x - x0, src_y - y0
                    if img.ndim == 2:
                        out[y, x] = (1 - dx) * (1 - dy) * img_f[y0, x0] + dx * (1 - dy) * img_f[y0, x1] +                                     (1 - dx) * dy * img_f[y1, x0] + dx * dy * img_f[y1, x1]
                    else:
                        for c in range(img.shape[2]):
                            out[y, x, c] = (1 - dx) * (1 - dy) * img_f[y0, x0, c] + dx * (1 - dy) * img_f[y0, x1, c] +                                            (1 - dx) * dy * img_f[y1, x0, c] + dx * dy * img_f[y1, x1, c]
    if method == "bilinear" and img.dtype == np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def translate(img, tx, ty):
    """Translate image.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    tx, ty : int
        Translation in x and y.

    Returns
    -------
    np.ndarray
        Translated image.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    if img.ndim == 2:
        out = np.zeros((H, W), dtype=img.dtype)
    else:
        out = np.zeros((H, W, img.shape[2]), dtype=img.dtype)

    src_y_start = max(0, -ty)
    src_y_end = min(H, H - ty)
    src_x_start = max(0, -tx)
    src_x_end = min(W, W - tx)
    dst_y_start = max(0, ty)
    dst_x_start = max(0, tx)

    h = src_y_end - src_y_start
    w = src_x_end - src_x_start

    if h > 0 and w > 0:
        out[dst_y_start:dst_y_start+h, dst_x_start:dst_x_start+w] = img[src_y_start:src_y_end, src_x_start:src_x_end]
    return out
