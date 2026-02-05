# main.py
from pathlib import Path
from MNISTDataset import MNISTDataset
from network.NeuralNetwork import NeuralNetwork
import numpy as np
import matplotlib.pyplot as plt

# Chemin dataset
file_path = Path("data\mnist.pkl.gz")
dataset = MNISTDataset(file_path, set_name="train")
X = dataset.get_all_images(as_2d=False)   # (50000, 784)
y = dataset.labels                        # (50000,)
best_model_path = "models/best_model.pkl"
best_acc = 0.0

# Architecture recommandée (plus de capacité)
layers_config = [
    (X.shape[1], 'relu'),   # 784
    (256, 'relu'),          # couche large pour capter les motifs globaux
    (128, 'relu'),          # consolidation
    (64, 'relu'),           # abstraction plus compacte
    (10, 'softmax')         # sortie finale
]


nn = NeuralNetwork(layers_config, learning_rate=0.1)

# Entraînement (mini-batch)

nn.train(X, y, epochs=10, batch_size=128, verbose=True)
acc = nn.accuracy(X, y)
if acc > 95 and acc > best_acc:
    best_acc = acc
    nn.save_npz(best_model_path)
    print(f"🌟 Nouveau meilleur modèle : {best_acc:.2f}% sauvegardé.")

# Statistiques finales
acc = nn.accuracy(X, y)
print("\n" + "="*50)
print(f"Dataset size : {len(X)}")
print(f"Accuracy final on train set : {acc:.2f}%")
print("="*50)

# Affiche métriques
nn.plot_metrics()

# Affiche quelques exemples
# for idx in [0, 10, 100, 1000, 1001]:
#     img = X[idx].reshape(28,28)
#     pred = nn.predict(X[idx:idx+1])[0]
#     true = y[idx]
#     plt.imshow(img, cmap='gray'); plt.title(f"idx={idx} truth={true} pred={pred}"); plt.axis('off'); plt.show()
