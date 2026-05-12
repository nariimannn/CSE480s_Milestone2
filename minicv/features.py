"""Feature extraction descriptors."""
import numpy as np
from .core import convolve2d
from .utils import _validate_image


def color_histogram(img, bins=8):
    """Compute normalized RGB color histogram.

    Parameters
    ----------
    img : np.ndarray
        RGB image.
    bins : int
        Bins per channel.

    Returns
    -------
    np.ndarray
        Flattened normalized histogram.
    """
    _validate_image(img, allow_gray=False)
    img_uint8 = img.astype(np.uint8)
    hist = np.zeros((bins, bins, bins), dtype=np.float64)
    bin_size = 256 // bins
    r = (img_uint8[:, :, 0] // bin_size).clip(0, bins - 1)
    g = (img_uint8[:, :, 1] // bin_size).clip(0, bins - 1)
    b = (img_uint8[:, :, 2] // bin_size).clip(0, bins - 1)
    np.add.at(hist, (r, g, b), 1)
    hist = hist.flatten()
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def hu_moments(img):
    """Compute Hu moments (7 invariant moments).

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.

    Returns
    -------
    np.ndarray
        7 Hu moments (log scale).
    """
    _validate_image(img, allow_rgb=False)
    img_f = img.astype(np.float64)

    y, x = np.mgrid[:img.shape[0], :img.shape[1]]

    m00 = img_f.sum()
    if m00 == 0:
        return np.zeros(7)

    x_bar = (x * img_f).sum() / m00
    y_bar = (y * img_f).sum() / m00

    def central_moment(p, q):
        return ((x - x_bar)**p * (y - y_bar)**q * img_f).sum()

    mu20 = central_moment(2, 0)
    mu02 = central_moment(0, 2)
    mu11 = central_moment(1, 1)
    mu30 = central_moment(3, 0)
    mu12 = central_moment(1, 2)
    mu21 = central_moment(2, 1)
    mu03 = central_moment(0, 3)

    mu20_n = mu20 / m00**2
    mu02_n = mu02 / m00**2
    mu11_n = mu11 / m00**2
    mu30_n = mu30 / m00**2.5
    mu12_n = mu12 / m00**2.5
    mu21_n = mu21 / m00**2.5
    mu03_n = mu03 / m00**2.5

    I1 = mu20_n + mu02_n
    I2 = (mu20_n - mu02_n)**2 + 4 * mu11_n**2
    I3 = (mu30_n - 3 * mu12_n)**2 + (3 * mu21_n - mu03_n)**2
    I4 = (mu30_n + mu12_n)**2 + (mu21_n + mu03_n)**2
    I5 = (mu30_n - 3 * mu12_n) * (mu30_n + mu12_n) * ((mu30_n + mu12_n)**2 - 3 * (mu21_n + mu03_n)**2) +           (3 * mu21_n - mu03_n) * (mu21_n + mu03_n) * (3 * (mu30_n + mu12_n)**2 - (mu21_n + mu03_n)**2)
    I6 = (mu20_n - mu02_n) * ((mu30_n + mu12_n)**2 - (mu21_n + mu03_n)**2) +           4 * mu11_n * (mu30_n + mu12_n) * (mu21_n + mu03_n)
    I7 = (3 * mu21_n - mu03_n) * (mu30_n + mu12_n) * ((mu30_n + mu12_n)**2 - 3 * (mu21_n + mu03_n)**2) -           (mu30_n - 3 * mu12_n) * (mu21_n + mu03_n) * (3 * (mu30_n + mu12_n)**2 - (mu21_n + mu03_n)**2)

    moments = np.array([I1, I2, I3, I4, I5, I6, I7])
    moments = np.sign(moments) * np.log10(np.abs(moments) + 1e-10)
    return moments


def hog(img, cell_size=8, num_bins=9):
    """Histogram of Oriented Gradients.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.
    cell_size : int
        Cell size in pixels.
    num_bins : int
        Number of orientation bins.

    Returns
    -------
    np.ndarray
        HOG feature vector.
    """
    _validate_image(img, allow_rgb=False)
    img_f = img.astype(np.float64)
    if img_f.max() > 1:
        img_f /= 255.0

    gx = np.zeros_like(img_f)
    gy = np.zeros_like(img_f)
    gx[:, 1:-1] = img_f[:, 2:] - img_f[:, :-2]
    gy[1:-1, :] = img_f[2:, :] - img_f[:-2, :]

    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx) * 180 / np.pi
    orientation = np.mod(orientation, 180)

    H, W = img.shape
    n_cells_y = H // cell_size
    n_cells_x = W // cell_size

    cell_hist = np.zeros((n_cells_y, n_cells_x, num_bins))
    bin_width = 180 / num_bins

    for i in range(n_cells_y):
        for j in range(n_cells_x):
            mag_cell = magnitude[i*cell_size:(i+1)*cell_size, j*cell_size:(j+1)*cell_size]
            ori_cell = orientation[i*cell_size:(i+1)*cell_size, j*cell_size:(j+1)*cell_size]
            for b in range(num_bins):
                low = b * bin_width
                high = (b + 1) * bin_width
                if b == num_bins - 1:
                    mask = (ori_cell >= low) & (ori_cell <= high)
                else:
                    mask = (ori_cell >= low) & (ori_cell < high)
                cell_hist[i, j, b] = mag_cell[mask].sum()

    # Block normalization (2x2 blocks)
    eps = 1e-5
    n_blocks_y = n_cells_y - 1
    n_blocks_x = n_cells_x - 1
    hog_vec = []
    for i in range(n_blocks_y):
        for j in range(n_blocks_x):
            block = cell_hist[i:i+2, j:j+2, :].flatten()
            block /= np.sqrt(np.sum(block**2) + eps**2)
            hog_vec.extend(block)
    return np.array(hog_vec)


def lbp(img, P=8, R=1):
    """Local Binary Patterns.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image.
    P : int
        Number of points.
    R : int
        Radius.

    Returns
    -------
    np.ndarray
        LBP histogram (uniform patterns).
    """
    _validate_image(img, allow_rgb=False)
    img_f = img.astype(np.float64)
    H, W = img.shape
    lbp_img = np.zeros((H, W), dtype=np.uint32)

    angles = 2 * np.pi * np.arange(P) / P
    for i, angle in enumerate(angles):
        dy = -R * np.sin(angle)
        dx = R * np.cos(angle)
        y = np.arange(H).reshape(-1, 1) + dy
        x = np.arange(W).reshape(1, -1) + dx
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        y1, x1 = y0 + 1, x0 + 1
        wy, wx = y - y0, x - x0

        y0 = np.clip(y0, 0, H - 1)
        y1 = np.clip(y1, 0, H - 1)
        x0 = np.clip(x0, 0, W - 1)
        x1 = np.clip(x1, 0, W - 1)

        interp = (1 - wx) * (1 - wy) * img_f[y0, x0] + wx * (1 - wy) * img_f[y0, x1] +                  (1 - wx) * wy * img_f[y1, x0] + wx * wy * img_f[y1, x1]
        lbp_img |= (interp >= img_f).astype(np.uint32) << i

    # Uniform patterns (<= 2 transitions)
    def transitions(pattern):
        bits = [(pattern >> i) & 1 for i in range(P)]
        bits += [bits[0]]
        return sum(bits[i] != bits[i+1] for i in range(P))

    uniform = {p for p in range(2**P) if transitions(p) <= 2}
    lbp_uniform = np.vectorize(lambda x: x if x in uniform else 2**P)(lbp_img)
    hist, _ = np.histogram(lbp_uniform, bins=2**P + 1, range=(0, 2**P + 1))
    hist = hist.astype(np.float64)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist
