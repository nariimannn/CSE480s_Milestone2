"""Models: KNN, Softmax Regression, CNN (all from scratch)."""
import numpy as np
import json
import os


# ===================== KNN =====================
class KNNClassifier:
    """k-Nearest Neighbors from scratch."""
    
    def __init__(self, k=5, metric="euclidean"):
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        self.X_train = X.astype(np.float64)
        self.y_train = y.astype(int)
    
    def _distance(self, X):
        if self.metric == "euclidean":
            return np.sqrt(np.maximum(
                np.sum(X**2, axis=1, keepdims=True) + 
                np.sum(self.X_train**2, axis=1, keepdims=True).T - 
                2 * X @ self.X_train.T, 0
            ))
        elif self.metric == "manhattan":
            return np.sum(np.abs(X[:, None, :] - self.X_train[None, :, :]), axis=2)
        else:
            raise ValueError("metric must be 'euclidean' or 'manhattan'")
    
    def predict(self, X):
        X = X.astype(np.float64)
        dists = self._distance(X)
        nearest = np.argsort(dists, axis=1)[:, :self.k]
        nearest_labels = self.y_train[nearest]
        preds = []
        for labels in nearest_labels:
            unique, counts = np.unique(labels, return_counts=True)
            preds.append(unique[np.argmax(counts)])
        return np.array(preds)
    
    def score(self, X, y):
        return np.mean(self.predict(X) == y)


# ===================== Softmax Regression =====================
class SoftmaxRegression:
    """Multiclass softmax regression from scratch."""
    
    def __init__(self, n_features, n_classes, lr=0.01, reg_lambda=0.01):
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.W = np.random.randn(n_features, n_classes) * np.sqrt(2.0 / n_features)
        self.b = np.zeros(n_classes)
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    def _softmax(self, z):
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def _cross_entropy(self, probs, y):
        eps = 1e-12
        probs = np.clip(probs, eps, 1 - eps)
        n = y.shape[0]
        log_likelihood = -np.log(probs[np.arange(n), y])
        return np.sum(log_likelihood) / n
    
    def forward(self, X):
        logits = X @ self.W + self.b
        probs = self._softmax(logits)
        return logits, probs
    
    def compute_loss(self, X, y):
        _, probs = self.forward(X)
        ce = self._cross_entropy(probs, y)
        l2 = 0.5 * self.reg_lambda * np.sum(self.W ** 2)
        return ce + l2
    
    def backward(self, X, y, probs):
        n = X.shape[0]
        y_onehot = np.zeros_like(probs)
        y_onehot[np.arange(n), y] = 1
        dlogits = (probs - y_onehot) / n
        dW = X.T @ dlogits + self.reg_lambda * self.W
        db = np.sum(dlogits, axis=0)
        return dW, db
    
    def predict(self, X):
        _, probs = self.forward(X)
        return np.argmax(probs, axis=1)
    
    def score(self, X, y):
        return np.mean(self.predict(X) == y)
    
    def get_params(self):
        return {"W": self.W.copy(), "b": self.b.copy()}
    
    def set_params(self, params):
        self.W = params["W"].copy()
        self.b = params["b"].copy()


# ===================== Vectorized CNN =====================

def im2col(x, kH, kW, stride=1, pad=0):
    """Convert image batches to column format for fast convolution."""
    N, C, H, W = x.shape
    out_h = (H + 2*pad - kH) // stride + 1
    out_w = (W + 2*pad - kW) // stride + 1
    
    if pad > 0:
        x = np.pad(x, ((0,0), (0,0), (pad,pad), (pad,pad)), mode='constant')
    
    col = np.zeros((N, C, kH, kW, out_h, out_w))
    for i in range(kH):
        i_max = i + stride * out_h
        for j in range(kW):
            j_max = j + stride * out_w
            col[:, :, i, j, :, :] = x[:, :, i:i_max:stride, j:j_max:stride]
    
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col, out_h, out_w


def col2im(col, x_shape, kH, kW, stride=1, pad=0):
    """Convert columns back to image format."""
    N, C, H, W = x_shape
    out_h = (H + 2*pad - kH) // stride + 1
    out_w = (W + 2*pad - kW) // stride + 1
    
    col = col.reshape(N, out_h, out_w, C, kH, kW).transpose(0, 3, 4, 5, 1, 2)
    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1))
    
    for i in range(kH):
        i_max = i + stride * out_h
        for j in range(kW):
            j_max = j + stride * out_w
            img[:, :, i:i_max:stride, j:j_max:stride] += col[:, :, i, j, :, :]
    
    return img[:, :, pad:H+pad, pad:W+pad]


class Conv2D:
    """Fast vectorized 2D Convolution using im2col."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, pad=1):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        
        # He init
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.b = np.zeros(out_channels)
        
        self.x = None
        self.col = None
        self.col_W = None
        self.dW = None
        self.db = None
        self.x_shape = None
    
    def forward(self, x):
        self.x = x
        self.x_shape = x.shape
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        
        self.col, out_h, out_w = im2col(x, FH, FW, self.stride, self.pad)
        self.col_W = self.W.reshape(FN, -1).T  # (C*FH*FW, FN)
        out = self.col @ self.col_W + self.b   # (N*out_h*out_w, FN)
        out = out.reshape(N, out_h, out_w, FN).transpose(0, 3, 1, 2)
        return out
    
    def backward(self, dout):
        FN, C, FH, FW = self.W.shape
        N = dout.shape[0]
        
        dout = dout.transpose(0, 2, 3, 1).reshape(-1, FN)
        self.db = np.sum(dout, axis=0)
        self.dW = self.col.T @ dout
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)
        
        dcol = dout @ self.col_W.T
        dx = col2im(dcol, self.x_shape, FH, FW, self.stride, self.pad)
        return dx


class ReLU:
    def __init__(self):
        self.mask = None
    
    def forward(self, x):
        self.mask = (x > 0)
        return x * self.mask
    
    def backward(self, dout):
        return dout * self.mask


class MaxPool2D:
    """Fast vectorized Max Pooling."""
    
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.x = None
        self.arg_max = None
        self.x_shape = None
    
    def forward(self, x):
        self.x = x
        self.x_shape = x.shape
        N, C, H, W = x.shape
        out_h = H // self.stride
        out_w = W // self.stride
        
        # Reshape to (N, C, out_h, pool_h, out_w, pool_w)
        col = x.reshape(N, C, out_h, self.pool_size, out_w, self.pool_size)
        col = col.transpose(0, 1, 2, 4, 3, 5).reshape(N*C*out_h*out_w, self.pool_size*self.pool_size)
        
        self.arg_max = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        out = out.reshape(N, C, out_h, out_w)
        return out
    
    def backward(self, dout):
        N, C, out_h, out_w = dout.shape
        pool_size = self.pool_size * self.pool_size
        
        dmax = np.zeros((dout.size, pool_size))
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(N, C, out_h, out_w, self.pool_size, self.pool_size)
        
        dx = dmax.transpose(0, 1, 2, 4, 3, 5).reshape(self.x_shape)
        return dx


class Flatten:
    def __init__(self):
        self.shape = None
    
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)
    
    def backward(self, dout):
        return dout.reshape(self.shape)


class Linear:
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros(out_features)
        self.x = None
        self.dW = None
        self.db = None
    
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    
    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = np.sum(dout, axis=0)
        return dout @ self.W.T


class SoftmaxCrossEntropy:
    def __init__(self):
        self.probs = None
        self.y = None
    
    def forward(self, x, y):
        self.y = y
        z = x - np.max(x, axis=1, keepdims=True)
        exp_z = np.exp(z)
        self.probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        eps = 1e-12
        probs_clip = np.clip(self.probs, eps, 1 - eps)
        n = y.shape[0]
        loss = -np.sum(np.log(probs_clip[np.arange(n), y])) / n
        return loss
    
    def backward(self):
        n = self.y.shape[0]
        dx = self.probs.copy()
        dx[np.arange(n), self.y] -= 1
        return dx / n


class SimpleCNN:
    """Fast vectorized CNN from scratch."""
    
    def __init__(self, input_shape=(3, 64, 64), num_classes=6):
        C, H, W = input_shape
        self.conv1 = Conv2D(C, 16, kernel_size=3, stride=1, pad=1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(pool_size=2, stride=2)
        
        self.conv2 = Conv2D(16, 32, kernel_size=3, stride=1, pad=1)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(pool_size=2, stride=2)
        
        flat_dim = 32 * (H // 4) * (W // 4)
        self.flatten = Flatten()
        self.fc1 = Linear(flat_dim, 128)
        self.relu3 = ReLU()
        self.fc2 = Linear(128, num_classes)
        self.loss_fn = SoftmaxCrossEntropy()
        
        self.layers = [
            self.conv1, self.relu1, self.pool1,
            self.conv2, self.relu2, self.pool2,
            self.flatten, self.fc1, self.relu3, self.fc2
        ]
    
    def forward(self, x, y=None):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        if y is not None:
            loss = self.loss_fn.forward(out, y)
            return out, loss
        return out
    
    def backward(self):
        dout = self.loss_fn.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
    
    def predict(self, x):
        out = self.forward(x)
        return np.argmax(out, axis=1)
    
    def score(self, x, y):
        return np.mean(self.predict(x) == y)
    
    def get_params(self):
        params = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):
                params[f'W_{i}'] = layer.W.copy()
                params[f'b_{i}'] = layer.b.copy()
        return params
    
    def set_params(self, params):
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'W'):
                layer.W = params[f'W_{i}'].copy()
                layer.b = params[f'b_{i}'].copy()