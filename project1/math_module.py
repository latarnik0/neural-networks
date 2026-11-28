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