"""Feature extraction and MRMR selection."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import minicv as cv


def extract_features_single(img, target_size=(64, 64)):
    """Extract all features for a single image.

    Feature families:
    1. Color histogram (global descriptor)
    2. Hu moments (global descriptor)
    3. HOG (gradient descriptor)
    4. LBP (gradient/texture descriptor)

    Parameters
    ----------
    img : np.ndarray
        RGB image.
    target_size : tuple
        Resize target before feature extraction.

    Returns
    -------
    np.ndarray
        Concatenated feature vector.
    dict
        Feature name to slice indices.
    """
    # Resize to consistent size
    img_resized = cv.resize(img, target_size[0], target_size[1], method="bilinear")
    gray = cv.to_grayscale(img_resized)

    # 1. Color histogram (RGB, 8 bins per channel = 512 dims)
    color_hist = cv.color_histogram(img_resized, bins=8)

    # 2. Hu moments (7 dims)
    hu = cv.hu_moments(gray)

    # 3. HOG
    hog_vec = cv.hog(gray, cell_size=8, num_bins=9)

    # 4. LBP
    lbp_vec = cv.lbp(gray, P=8, R=1)

    features = np.concatenate([color_hist, hu, hog_vec, lbp_vec])

    idx = 0
    feature_map = {}
    feature_map['color_hist'] = (idx, idx + len(color_hist))
    idx += len(color_hist)
    feature_map['hu_moments'] = (idx, idx + len(hu))
    idx += len(hu)
    feature_map['hog'] = (idx, idx + len(hog_vec))
    idx += len(hog_vec)
    feature_map['lbp'] = (idx, idx + len(lbp_vec))

    return features, feature_map


def extract_features_batch(images, target_size=(64, 64)):
    """Extract features for a batch of images.

    Parameters
    ----------
    images : np.ndarray
        Array of images.
    target_size : tuple
        Resize target.

    Returns
    -------
    np.ndarray
        Feature matrix (N, D).
    dict
        Feature name to slice indices.
    """
    all_features = []
    feature_map = None
    for img in images:
        feats, fmap = extract_features_single(img, target_size)
        all_features.append(feats)
        if feature_map is None:
            feature_map = fmap
    return np.array(all_features), feature_map


def mrmr_select(X, y, K, method="MID"):
    """Minimum Redundancy Maximum Relevance feature selection.
    
    Uses the mrmr_selection library if available, otherwise a simple
    mutual-information based greedy selection.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix (N, D).
    y : np.ndarray
        Labels (N,).
    K : int
        Number of features to select.
    method : str
        MRMR method.
    
    Returns
    -------
    np.ndarray
        Selected feature indices.
    """
    try:
        import pandas as pd
        import mrmr
        selected = mrmr.mrmr_classif(X=pd.DataFrame(X), y=pd.Series(y), K=K)
        return np.array(selected)
    except ImportError:
        pass
    
    # Pure NumPy fallback — no sklearn needed
    relevance = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        groups = [X[y == c, j] for c in np.unique(y)]
        overall_mean = X[:, j].mean()
        ssb = sum(len(g) * (g.mean() - overall_mean)**2 for g in groups)
        ssw = sum(((g - g.mean())**2).sum() for g in groups)
        relevance[j] = ssb / (ssw + 1e-10)
    
    D = X.shape[1]
    K = min(K, D)
    selected = []
    remaining = set(range(D))
    
    # First feature: max relevance
    first = np.argmax(relevance)
    selected.append(first)
    remaining.remove(first)
    
    # Greedy selection
    for _ in range(K - 1):
        best_score = -np.inf
        best_feat = None
        for feat in remaining:
            rel = relevance[feat]
            red = np.mean([np.abs(np.corrcoef(X[:, feat], X[:, s])[0, 1]) for s in selected])
            score = rel - red
            if score > best_score:
                best_score = score
                best_feat = feat
        if best_feat is not None:
            selected.append(best_feat)
            remaining.remove(best_feat)
    
    return np.array(selected)