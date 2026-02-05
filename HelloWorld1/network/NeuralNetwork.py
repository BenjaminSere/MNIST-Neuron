# NeuralNetwork.py

# -----------------------------
# NeuralNetwork
# -----------------------------
from matplotlib import pyplot as plt
import numpy as np
import os

from network.Layer import Layer

# -----------------------------
# Utilitaires loss / one-hot
# -----------------------------
def one_hot_encode(y, num_classes):
    return np.eye(num_classes)[y]

def cross_entropy_loss(y_pred, y_true):
    # y_pred: (m, C) probabilités ; y_true: (m, C) one-hot
    m = y_true.shape[0]
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    loss = -np.sum(y_true * np.log(y_pred)) / m
    return loss


class NeuralNetwork:
    def __init__(self, layers_config, learning_rate=0.01):
        """
        layers_config: [(n_in, act), (n_hidden, act), ..., (n_out, 'softmax')]
        Exemple: [(784,'relu'), (128,'relu'), (64,'relu'), (10,'softmax')]
        """
        self.learning_rate = learning_rate
        self.layers = []
        self.loss_history = []
        self.acc_history = []

        for i in range(1, len(layers_config)):
            n_in = layers_config[i-1][0]
            n_out, act = layers_config[i]
            self.layers.append(Layer(n_in, n_out, activation=act))

    def _ensure_2d(self, X):
        X = np.array(X)
        if X.ndim == 1:
            return X.reshape(1, -1)
        return X

    def forward(self, X):
        X = self._ensure_2d(X)
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, y_pred, y_true):
        # y_pred, y_true: (m, C)
        m = y_true.shape[0]
        dA = (y_pred - y_true) 
        for layer in reversed(self.layers):
            dA = layer.backward(dA, self.learning_rate)

    def predict(self, X):
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)

    def accuracy(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y) * 100

    def train(self, X, y, epochs=20, batch_size=128, verbose=True):
        """
        X: (m, n_features), y: (m,) labels 0..C-1
        """
        X = np.array(X)
        y = np.array(y, dtype=int)
        n_samples = X.shape[0]
        n_classes = self.layers[-1].n_output


        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(n_samples)
            X_shuf = X[perm]
            y_shuf = y[perm]

            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                xb = X_shuf[start:start+batch_size]
                yb = y_shuf[start:start+batch_size]
                yb_enc = one_hot_encode(yb, n_classes)

                y_pred = self.forward(xb)           # (batch, C)
                loss = cross_entropy_loss(y_pred, yb_enc)
                epoch_loss += loss * xb.shape[0]    # somme pondérée
                self.backward(y_pred, yb_enc)

            epoch_loss /= n_samples
            acc = self.accuracy(X, y)

            self.loss_history.append(epoch_loss)
            self.acc_history.append(acc)

            if verbose:
                print(f"Epoch {epoch:3d}/{epochs} - Loss: {epoch_loss:.4f} - Acc: {acc:.2f}%")

    def plot_metrics(self):
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(self.loss_history, label='Loss', linewidth=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax2 = ax1.twinx()
        ax2.plot(self.acc_history, 'g--', label='Accuracy (%)', linewidth=2)
        ax2.set_ylabel("Accuracy (%)")
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc='center right')
        ax1.grid(True)
        plt.title("Training metrics")
        plt.show()


    def save_npz(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            'learning_rate': self.learning_rate,
            'num_layers': len(self.layers),
        }

        # Sauvegarde de chaque couche
        for i, layer in enumerate(self.layers):
            data[f"W_{i}"] = layer.W
            data[f"b_{i}"] = layer.b
            data[f"activation_{i}"] = layer.activation
            data[f"n_in_{i}"] = layer.n_input
            data[f"n_out_{i}"] = layer.n_output

        np.savez_compressed(filepath, **data)


    @staticmethod
    def load_npz(filepath):
        data = np.load(filepath, allow_pickle=True)
        learning_rate = float(data['learning_rate'])
        num_layers = int(data['num_layers'])

        # Reconstruire la config exacte
        layers_config = []
        for i in range(num_layers):
            n_in = int(data[f"n_in_{i}"])
            n_out = int(data[f"n_out_{i}"])
            activation = data[f"activation_{i}"].item()
            layers_config.append((n_out, activation))

        # La première entrée (784, 'relu') doit être précédée d'un dummy input
        # pour correspondre à ton init : (n_in, act), (n_hidden, act), ..., (n_out, softmax)
        layers_config = [(int(data["n_in_0"]), data["activation_0"].item())] + layers_config

        nn = NeuralNetwork(layers_config, learning_rate=learning_rate)

        # Recharge les poids
        for i, layer in enumerate(nn.layers):
            layer.W = data[f"W_{i}"]
            layer.b = data[f"b_{i}"]

        print(f"✅ Modèle chargé depuis '{filepath}' (format .npz)")
        return nn
