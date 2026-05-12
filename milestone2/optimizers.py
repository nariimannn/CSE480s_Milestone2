"""Optimizers with LR schedules and safety features."""
import numpy as np


class SGD:
    """Stochastic Gradient Descent."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        """
        Parameters
        ----------
        params : dict
            {'W': W, 'b': b} or list of such dicts.
        lr : float
            Learning rate.
        momentum : float
            Momentum coefficient.
        weight_decay : float
            L2 regularization.
        """
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = {}

        if isinstance(params, dict):
            params = [params]
        self.params = params

        for i, p in enumerate(params):
            for key in p:
                if hasattr(p[key], 'shape'):
                    self.velocities[f"{i}_{key}"] = np.zeros_like(p[key])

    def step(self, grads):
        """Update parameters.

        Parameters
        ----------
        grads : list of dict
            Gradients matching params structure.
        """
        for i, (p, g) in enumerate(zip(self.params, grads)):
            for key in p:
                if key not in g:
                    continue
                v_key = f"{i}_{key}"
                grad = g[key] + self.weight_decay * p[key]
                if self.momentum > 0:
                    self.velocities[v_key] = self.momentum * self.velocities[v_key] - self.lr * grad
                    p[key] += self.velocities[v_key]
                else:
                    p[key] -= self.lr * grad

    def get_state(self):
        return {"lr": self.lr, "momentum": self.momentum, "weight_decay": self.weight_decay, "velocities": {k: v.copy() for k, v in self.velocities.items()}}

    def set_state(self, state):
        self.lr = state["lr"]
        self.momentum = state["momentum"]
        self.weight_decay = state["weight_decay"]
        self.velocities = {k: v.copy() for k, v in state["velocities"].items()}


class Adam:
    """Adam optimizer."""

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        if isinstance(params, dict):
            params = [params]
        self.params = params

        self.m = {}
        self.v = {}
        for i, p in enumerate(params):
            for key in p:
                if hasattr(p[key], 'shape'):
                    self.m[f"{i}_{key}"] = np.zeros_like(p[key])
                    self.v[f"{i}_{key}"] = np.zeros_like(p[key])

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            for key in p:
                if key not in g:
                    continue
                vkey = f"{i}_{key}"
                grad = g[key] + self.weight_decay * p[key]
                self.m[vkey] = self.beta1 * self.m[vkey] + (1 - self.beta1) * grad
                self.v[vkey] = self.beta2 * self.v[vkey] + (1 - self.beta2) * (grad ** 2)
                m_hat = self.m[vkey] / (1 - self.beta1 ** self.t)
                v_hat = self.v[vkey] / (1 - self.beta2 ** self.t)
                p[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def get_state(self):
        return {
            "lr": self.lr, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps,
            "weight_decay": self.weight_decay, "t": self.t,
            "m": {k: v.copy() for k, v in self.m.items()},
            "v": {k: v.copy() for k, v in self.v.items()}
        }

    def set_state(self, state):
        self.lr = state["lr"]
        self.beta1 = state["beta1"]
        self.beta2 = state["beta2"]
        self.eps = state["eps"]
        self.weight_decay = state["weight_decay"]
        self.t = state["t"]
        self.m = {k: v.copy() for k, v in state["m"].items()}
        self.v = {k: v.copy() for k, v in state["v"].items()}


# ===================== LR Schedules =====================
class StepDecay:
    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.initial_lr = optimizer.lr

    def step(self, epoch):
        self.optimizer.lr = self.initial_lr * (self.gamma ** (epoch // self.step_size))


class ExponentialDecay:
    def __init__(self, optimizer, gamma=0.95):
        self.optimizer = optimizer
        self.gamma = gamma
        self.initial_lr = optimizer.lr

    def step(self, epoch):
        self.optimizer.lr = self.initial_lr * (self.gamma ** epoch)


class CosineAnnealing:
    def __init__(self, optimizer, T_max, eta_min=0):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.initial_lr = optimizer.lr

    def step(self, epoch):
        import math
        self.optimizer.lr = self.eta_min + (self.initial_lr - self.eta_min) * (1 + math.cos(math.pi * epoch / self.T_max)) / 2


class ReduceOnPlateau:
    def __init__(self, optimizer, factor=0.5, patience=5, min_lr=1e-6):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.best_loss = float('inf')
        self.wait = 0

    def step(self, epoch, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                new_lr = max(self.optimizer.lr * self.factor, self.min_lr)
                self.optimizer.lr = new_lr
                self.wait = 0
