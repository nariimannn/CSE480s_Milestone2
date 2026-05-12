"""Training loops with logging and checkpointing."""
import numpy as np
import json
import csv
import os


def train_softmax(model, X_train, y_train, X_val, y_val, optimizer, lr_scheduler=None,
                  epochs=100, batch_size=64, patience=10, grad_clip=5.0,
                  checkpoint_dir="outputs/checkpoints", log_dir="outputs/logs",
                  run_name="softmax_run"):
    """Train Softmax Regression.

    Parameters
    ----------
    model : SoftmaxRegression
        Model instance.
    X_train, y_train : np.ndarray
        Training data.
    X_val, y_val : np.ndarray
        Validation data.
    optimizer : SGD or Adam
        Optimizer instance.
    lr_scheduler : object, optional
        LR scheduler.
    epochs : int
        Number of epochs.
    batch_size : int
        Batch size.
    patience : int
        Early stopping patience.
    grad_clip : float
        Gradient clipping max norm.
    checkpoint_dir, log_dir : str
        Output directories.
    run_name : str
        Run identifier.

    Returns
    -------
    dict
        Training history.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"{run_name}_logs.csv")
    checkpoint_path = os.path.join(checkpoint_dir, f"{run_name}_best.npz")
    config_path = os.path.join(checkpoint_dir, f"{run_name}_config.json")

    N = X_train.shape[0]
    best_val_loss = float('inf')
    patience_counter = 0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    with open(log_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"])

        for epoch in range(epochs):
            # Shuffle
            indices = np.random.permutation(N)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_losses = []
            for i in range(0, N, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                _, probs = model.forward(X_batch)
                loss = model.compute_loss(X_batch, y_batch)
                epoch_losses.append(loss)

                dW, db = model.backward(X_batch, y_batch, probs)

                # Gradient clipping
                grad_norm = np.sqrt(np.sum(dW**2) + np.sum(db**2))
                if grad_norm > grad_clip:
                    scale = grad_clip / grad_norm
                    dW *= scale
                    db *= scale

                optimizer.step([{"W": dW, "b": db}])

            train_loss = np.mean(epoch_losses)
            val_loss = model.compute_loss(X_val, y_val)
            train_acc = model.score(X_train, y_train)
            val_acc = model.score(X_val, y_val)

            if lr_scheduler is not None:
                if hasattr(lr_scheduler, 'step') and 'ReduceOnPlateau' in str(type(lr_scheduler)):
                    lr_scheduler.step(epoch, val_loss)
                elif hasattr(lr_scheduler, 'step'):
                    lr_scheduler.step(epoch)

            lr = optimizer.lr

            history["epoch"].append(epoch)
            history["train_loss"].append(float(train_loss))
            history["val_loss"].append(float(val_loss))
            history["train_acc"].append(float(train_acc))
            history["val_acc"].append(float(val_acc))
            history["lr"].append(float(lr))

            writer.writerow([epoch, train_loss, val_loss, train_acc, val_acc, lr])
            csvfile.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                np.savez(checkpoint_path, W=model.W, b=model.b,
                         optimizer_state=optimizer.get_state(), epoch=epoch)
                with open(config_path, 'w') as f:
                    json.dump({"run_name": run_name, "epochs": epochs, "batch_size": batch_size,
                               "patience": patience, "grad_clip": grad_clip, "best_epoch": epoch,
                               "best_val_loss": float(best_val_loss)}, f, indent=2)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                      f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, lr={lr:.6f}")

    return history


def train_cnn(model, X_train, y_train, X_val, y_val, optimizer, lr_scheduler=None,
              epochs=50, batch_size=32, patience=10, grad_clip=5.0,
              checkpoint_dir="outputs/checkpoints", log_dir="outputs/logs",
              run_name="cnn_run"):
    """Train CNN from scratch.

    Parameters are similar to train_softmax.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"{run_name}_logs.csv")
    checkpoint_path = os.path.join(checkpoint_dir, f"{run_name}_best.npz")
    config_path = os.path.join(checkpoint_dir, f"{run_name}_config.json")

    N = X_train.shape[0]
    best_val_loss = float('inf')
    patience_counter = 0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    with open(log_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"])

        for epoch in range(epochs):
            indices = np.random.permutation(N)
            epoch_losses = []

            for i in range(0, N, batch_size):
                X_batch = X_train[indices[i:i+batch_size]]
                y_batch = y_train[indices[i:i+batch_size]]

                _, loss = model.forward(X_batch, y_batch)
                epoch_losses.append(loss)
                model.backward()

                # Collect gradients
                grads = []
                for layer in model.layers:
                    g = {}
                    if hasattr(layer, 'dW'):
                        g['W'] = layer.dW
                        g['b'] = layer.db
                    grads.append(g)

                # Gradient clipping
                total_norm = 0
                for g in grads:
                    for key in g:
                        total_norm += np.sum(g[key]**2)
                total_norm = np.sqrt(total_norm)
                if total_norm > grad_clip:
                    scale = grad_clip / total_norm
                    for g in grads:
                        for key in g:
                            g[key] *= scale

                optimizer.step(grads)

            # Validation
            _, val_loss = model.forward(X_val, y_val)
            train_acc = model.score(X_train, y_train)
            val_acc = model.score(X_val, y_val)
            train_loss = np.mean(epoch_losses)

            if lr_scheduler is not None:
                if hasattr(lr_scheduler, 'step') and 'ReduceOnPlateau' in str(type(lr_scheduler)):
                    lr_scheduler.step(epoch, val_loss)
                elif hasattr(lr_scheduler, 'step'):
                    lr_scheduler.step(epoch)

            lr = optimizer.lr

            history["epoch"].append(epoch)
            history["train_loss"].append(float(train_loss))
            history["val_loss"].append(float(val_loss))
            history["train_acc"].append(float(train_acc))
            history["val_acc"].append(float(val_acc))
            history["lr"].append(float(lr))

            writer.writerow([epoch, train_loss, val_loss, train_acc, val_acc, lr])
            csvfile.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                np.savez(checkpoint_path, **model.get_params(),
                         optimizer_state=optimizer.get_state(), epoch=epoch)
                with open(config_path, 'w') as f:
                    json.dump({"run_name": run_name, "epochs": epochs, "batch_size": batch_size,
                               "patience": patience, "grad_clip": grad_clip, "best_epoch": epoch,
                               "best_val_loss": float(best_val_loss)}, f, indent=2)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

            if epoch % 5 == 0:
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                      f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, lr={lr:.6f}")

    return history


def resume_training(model, optimizer, checkpoint_path):
    """Resume training from checkpoint.

    Parameters
    ----------
    model : SoftmaxRegression or SimpleCNN
        Model instance.
    optimizer : SGD or Adam
        Optimizer instance.
    checkpoint_path : str
        Path to .npz checkpoint.

    Returns
    -------
    int
        Epoch to resume from.
    """
    data = np.load(checkpoint_path, allow_pickle=True)
    model.set_params({k: data[k] for k in data if k not in ['optimizer_state', 'epoch']})
    optimizer.set_state(data['optimizer_state'].item())
    return int(data['epoch'])
