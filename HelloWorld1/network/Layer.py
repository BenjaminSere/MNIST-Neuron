# Layer.py
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Activations
# -----------------------------
def relu(z): return np.maximum(0, z)
def relu_derivative(z): return (z > 0).astype(float)
def softmax(z):
    e_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e_z / e_z.sum(axis=1, keepdims=True)

# -----------------------------
# Layer
# -----------------------------
class Layer:
    def __init__(self, n_input, n_output, activation='relu'):
        self.n_input = n_input
        self.n_output = n_output
        self.activation = activation.lower()

        # Initialisation adaptée
        if self.activation == 'relu':
            # He init
            self.W = np.random.randn(n_output, n_input) * np.sqrt(2.0 / max(1, n_input))
        else:
            # Xavier / Glorot pour softmax / autres
            self.W = np.random.randn(n_output, n_input) * np.sqrt(1.0 / max(1, n_input))
        self.b = np.zeros((1, n_output))

    def forward(self, X):
        """
        X: (m, n_input)
        returns A: (m, n_output)
        """
        # stocke pour backward
        self.X = X
        self.Z = X @ self.W.T + self.b  # (m, n_output)
        if self.activation == 'relu':
            self.A = relu(self.Z)
        elif self.activation == 'softmax':
            self.A = softmax(self.Z)
        else:
            raise ValueError("Activation inconnue")
        return self.A

    def backward(self, dA, learning_rate):
        # dA: (m, n_output) gradient de la sortie de cette couche
        if self.activation == 'relu':
            dZ = dA * relu_derivative(self.Z)
        else:
            # softmax + cross-entropy -> dZ = dA (on fournit déjà y_pred - y_true)
            dZ = dA

        m = max(1, self.X.shape[0])
        dW = (dZ.T @ self.X) / m           # (n_output, n_input)
        db = np.sum(dZ, axis=0, keepdims=True) / m  # (1, n_output)
        dA_prev = dZ @ self.W              # (m, n_input)

        # mise à jour
        self.W -= learning_rate * dW
        self.b -= learning_rate * db

        return dA_prev