"""Evaluation metrics computed from scratch."""
import numpy as np
import matplotlib.pyplot as plt


def accuracy(y_true, y_pred):
    """Compute accuracy."""
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred, num_classes):
    """Compute confusion matrix.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        True and predicted labels.
    num_classes : int
        Number of classes.

    Returns
    -------
    np.ndarray
        (num_classes, num_classes) confusion matrix.
    """
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def precision_recall_f1(cm):
    """Compute per-class precision, recall, F1.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix.

    Returns
    -------
    dict
        {'precision': array, 'recall': array, 'f1': array}
    """
    num_classes = cm.shape[0]
    precision = np.zeros(num_classes)
    recall = np.zeros(num_classes)
    f1 = np.zeros(num_classes)

    for c in range(num_classes):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp
        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c]) if (precision[c] + recall[c]) > 0 else 0

    return {"precision": precision, "recall": recall, "f1": f1}


def macro_f1(f1_scores):
    """Macro-averaged F1."""
    return np.mean(f1_scores)


def weighted_f1(f1_scores, support):
    """Weighted-averaged F1."""
    return np.sum(f1_scores * support) / np.sum(support)


def evaluate_model(model, X_test, y_test, num_classes, class_names=None, save_path=None):
    """Full evaluation of a model.

    Parameters
    ----------
    model : object
        Model with predict method.
    X_test, y_test : np.ndarray
        Test data.
    num_classes : int
        Number of classes.
    class_names : list, optional
        Class name strings.
    save_path : str, optional
        Path to save confusion matrix plot.

    Returns
    -------
    dict
        Evaluation results.
    """
    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, num_classes)
    metrics = precision_recall_f1(cm)
    support = np.sum(cm, axis=1)

    macro = macro_f1(metrics["f1"])
    weighted = weighted_f1(metrics["f1"], support)

    results = {
        "accuracy": float(acc),
        "confusion_matrix": cm,
        "precision_per_class": metrics["precision"].tolist(),
        "recall_per_class": metrics["recall"].tolist(),
        "f1_per_class": metrics["f1"].tolist(),
        "macro_f1": float(macro),
        "weighted_f1": float(weighted)
    }

    # Plot confusion matrix
    if save_path:
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.colorbar()
        tick_marks = np.arange(num_classes)
        labels = class_names if class_names else [str(i) for i in range(num_classes)]
        plt.xticks(tick_marks, labels, rotation=45, ha='right')
        plt.yticks(tick_marks, labels)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.show()

    return results


def print_evaluation(results, class_names=None):
    """Pretty print evaluation results."""
    sep = "=" * 50
    print()
    print(sep)
    print("Accuracy: {:.4f}".format(results['accuracy']))
    print("Macro F1: {:.4f}".format(results['macro_f1']))
    print("Weighted F1: {:.4f}".format(results['weighted_f1']))
    print()
    print("Per-class metrics:")
    names = class_names if class_names else ["Class {}".format(i) for i in range(len(results['precision_per_class']))]
    for i, name in enumerate(names):
        print("  {:12s}: Precision={:.4f}, Recall={:.4f}, F1={:.4f}".format(
            name, results['precision_per_class'][i], results['recall_per_class'][i], results['f1_per_class'][i]))
    print(sep)
    print()
