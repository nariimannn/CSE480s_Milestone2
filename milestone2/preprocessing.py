"""Preprocessing pipeline."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import minicv as cv


def preprocess_images(images, target_size=(64, 64), normalize_mode="minmax"):
    """Preprocess images: resize + normalize.

    Parameters
    ----------
    images : np.ndarray
        Array of images (N, H, W, C) or (N, H, W).
    target_size : tuple
        (height, width).
    normalize_mode : str or None
        'minmax', 'zscore', 'max', or None.

    Returns
    -------
    np.ndarray
        Preprocessed images.
    """
    processed = []
    for img in images:
        img_resized = cv.resize(img, target_size[0], target_size[1], method="bilinear")
        if normalize_mode:
            img_resized = cv.normalize(img_resized, mode=normalize_mode)
        processed.append(img_resized)
    return np.array(processed)
