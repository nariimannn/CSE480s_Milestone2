"""Dataset handling, splitting, and visualization."""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter


def download_cifar10_subset(root="data", num_classes=6, images_per_class=500):
    """Download CIFAR-10 and return a subset.

    Parameters
    ----------
    root : str
        Data root directory.
    num_classes : int
        Number of classes to select (max 10).
    images_per_class : int
        Images per class.

    Returns
    -------
    tuple
        (images, labels, class_names)
    """
    try:
        import torchvision
        import torchvision.transforms as T
    except ImportError:
        raise ImportError("torchvision is required for dataset download. Install: pip install torchvision")

    os.makedirs(root, exist_ok=True)
    dataset = torchvision.datasets.CIFAR10(root=root, train=True, download=True)

    class_names = dataset.classes[:num_classes]
    images = []
    labels = []

    for cls_idx in range(num_classes):
        cls_images = [np.array(dataset[i][0]) for i in range(len(dataset)) if dataset[i][1] == cls_idx]
        cls_images = cls_images[:images_per_class]
        images.extend(cls_images)
        labels.extend([cls_idx] * len(cls_images))

    images = np.array(images)
    labels = np.array(labels)

    # Save annotations
    ann_path = os.path.join(root, "annotations.json")
    with open(ann_path, "w") as f:
        json.dump({"class_names": class_names, "num_samples": len(labels)}, f, indent=2)

    return images, labels, class_names


def split_dataset(images, labels, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split dataset into train/val/test.

    Parameters
    ----------
    images : np.ndarray
        Image arrays.
    labels : np.ndarray
        Labels.
    train_ratio, val_ratio, test_ratio : float
        Ratios (must sum to 1).
    seed : int
        Random seed.

    Returns
    -------
    dict
        {'train': (X, y), 'val': (X, y), 'test': (X, y)}
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    np.random.seed(seed)
    n = len(labels)
    indices = np.random.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return {
        "train": (images[train_idx], labels[train_idx]),
        "val": (images[val_idx], labels[val_idx]),
        "test": (images[test_idx], labels[test_idx])
    }


def plot_class_distribution(labels, class_names, save_path=None):
    """Plot and save class distribution.

    Parameters
    ----------
    labels : np.ndarray
        Labels.
    class_names : list
        Class name strings.
    save_path : str, optional
        Path to save figure.
    """
    counts = Counter(labels)
    x = np.arange(len(class_names))
    heights = [counts.get(i, 0) for i in range(len(class_names))]

    plt.figure(figsize=(8, 5))
    plt.bar(x, heights, color='steelblue')
    plt.xticks(x, class_names, rotation=45, ha='right')
    plt.ylabel("Count")
    plt.title("Class Distribution")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    return dict(zip(class_names, heights))
