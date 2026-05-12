"""
minicv — Pure NumPy image processing library (Milestone 1)
CSE480: Machine Vision — Ain Shams University, Spring 2026
"""

from .io import read_image, export_image, to_grayscale, to_rgb
from .core import normalize, clip_pixels, pad, convolve2d, spatial_filter
from .filters import (
    mean_filter, gaussian_kernel, gaussian_filter, median_filter,
    threshold_global, threshold_otsu, threshold_adaptive,
    sobel_gradients, bit_plane_slice, histogram, histogram_equalization,
    laplacian_filter, unsharp_mask
)
from .transforms import resize, rotate, translate
from .features import color_histogram, hu_moments, hog, lbp
from .drawing import draw_point, draw_line, draw_rectangle, draw_polygon, draw_text

__all__ = [
    "read_image", "export_image", "to_grayscale", "to_rgb",
    "normalize", "clip_pixels", "pad", "convolve2d", "spatial_filter",
    "mean_filter", "gaussian_kernel", "gaussian_filter", "median_filter",
    "threshold_global", "threshold_otsu", "threshold_adaptive",
    "sobel_gradients", "bit_plane_slice", "histogram", "histogram_equalization",
    "laplacian_filter", "unsharp_mask",
    "resize", "rotate", "translate",
    "color_histogram", "hu_moments", "hog", "lbp",
    "draw_point", "draw_line", "draw_rectangle", "draw_polygon", "draw_text"
]
