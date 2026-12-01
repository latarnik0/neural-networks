import numpy as np

# <math module>

def relu(z):
    return np.maximum(0.0, z)


def relu_derivative(z):
    return (z > 0.0).astype(np.float64)


def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    y_pred_clipped = np.clip(y_pred, 1e-9, 1.0)
    correct_probs = y_pred_clipped[np.arange(len(y_true)), y_true]
    return -np.mean(np.log(correct_probs))

# </math module>

class MLP:
    def __init__(self, layer_sizes, seed=42):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []

        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            w = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
            b = np.zeros((1, n_out))
            self.weights.append(w)
            self.biases.append(b)

        self.z_cache = []
        self.a_cache = []
        self.grad_w = []
        self.grad_b = []

    def forward(self, x):
        self.z_cache = []
        self.a_cache = [x]
        a = x

        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            self.z_cache.append(z)
            if i < len(self.weights) - 1:
                a = relu(z)
            else:
                a = softmax(z)
            self.a_cache.append(a)
        return a

    def backward(self, y_true):
        n_samples = len(y_true)
        num_layers = len(self.weights)

        self.grad_w = [None] * num_layers
        self.grad_b = [None] * num_layers
        dz = self.a_cache[-1].copy()
        dz[np.arange(n_samples), y_true] -= 1.0
        dz /= n_samples

        for i in reversed(range(num_layers)):
            a_prev = self.a_cache[i]
            self.grad_w[i] = a_prev.T @ dz
            self.grad_b[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da_prev = dz @ self.weights[i].T
                dz = da_prev * relu_derivative(self.z_cache[i - 1])

    def update(self, learning_rate):
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * self.grad_w[i]
            self.biases[i] -= learning_rate * self.grad_b[i]

    def predict(self, x):
        probs = self.forward(x)
        return np.argmax(probs, axis=1)
