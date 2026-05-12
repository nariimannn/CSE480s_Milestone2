"""Image augmentation transforms using minicv."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import minicv as cv


def augment_horizontal_flip(img):
    """Horizontal flip."""
    return np.fliplr(img).copy()


def augment_vertical_flip(img):
    """Vertical flip."""
    return np.flipud(img).copy()


def augment_rotation(img, angle_range=(-15, 15)):
    """Random rotation."""
    angle = np.random.uniform(*angle_range)
    return cv.rotate(img, angle, method="bilinear")


def augment_translation(img, max_shift=5):
    """Random translation."""
    tx = np.random.randint(-max_shift, max_shift + 1)
    ty = np.random.randint(-max_shift, max_shift + 1)
    return cv.translate(img, tx, ty)


def augment_brightness(img, delta=0.2):
    """Random brightness adjustment."""
    factor = np.random.uniform(1 - delta, 1 + delta)
    adjusted = img.astype(np.float64) * factor
    return np.clip(adjusted, 0, 255).astype(np.uint8) if img.dtype == np.uint8 else np.clip(adjusted, 0, 1)


def augment_gaussian_noise(img, sigma=0.01):
    """Add Gaussian noise."""
    noise = np.random.normal(0, sigma, img.shape)
    noisy = img.astype(np.float64) + noise
    if img.dtype == np.uint8:
        return np.clip(noisy, 0, 255).astype(np.uint8)
    return np.clip(noisy, 0, 1)


def augment_crop_and_resize(img, crop_ratio=0.9):
    """Random crop then resize back."""
    H, W = img.shape[:2]
    new_h, new_w = int(H * crop_ratio), int(W * crop_ratio)
    top = np.random.randint(0, H - new_h + 1)
    left = np.random.randint(0, W - new_w + 1)
    cropped = img[top:top+new_h, left:left+new_w]
    return cv.resize(cropped, H, W, method="bilinear")


AUGMENTATIONS = [
    augment_horizontal_flip,
    augment_vertical_flip,
    augment_rotation,
    augment_translation,
    augment_brightness,
    augment_gaussian_noise,
    augment_crop_and_resize,
]


def apply_augmentations(images, labels, num_augment_per_image=2, seed=42):
    """Apply random augmentations to training images.

    Parameters
    ----------
    images : np.ndarray
        Training images.
    labels : np.ndarray
        Training labels.
    num_augment_per_image : int
        Number of augmented copies per image.
    seed : int
        Random seed.

    Returns
    -------
    tuple
        (augmented_images, augmented_labels)
    """
    np.random.seed(seed)
    aug_images = []
    aug_labels = []
    for img, lbl in zip(images, labels):
        for _ in range(num_augment_per_image):
            aug_fn = np.random.choice(AUGMENTATIONS)
            aug_img = aug_fn(img)
            aug_images.append(aug_img)
            aug_labels.append(lbl)
    return np.array(aug_images), np.array(aug_labels)
