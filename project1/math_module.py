import numpy as np

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    if z > 0:
        return 1.0
    return 0.0

def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy(y_true, y_pred):
    y_pred_clipped = np.clip(y_pred, 1e-9, 1.0)
    n_samples = len(y_true)
    correct_probs = y_pred_clipped[np.arange(n_samples), y_true]
    return -np.mean(np.log(correct_probs))