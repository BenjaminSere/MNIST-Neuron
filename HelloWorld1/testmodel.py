from network.NeuralNetwork import NeuralNetwork
from PIL import Image
import numpy as np
from PIL import ImageOps

# Charger le meilleur modèle sauvegardé
nn = NeuralNetwork.load_npz("models/best_model.pkl99.npz")

# Conversion en tableau numpy normalisé
img = Image.open("myDraw/drawing_28x28.png").convert("L")
img = ImageOps.invert(img)                 # noir ↔ blanc si besoin
img = ImageOps.autocontrast(img)           # améliore contraste
img = img.resize((28, 28), Image.LANCZOS)  # assure bonne taille
arr = np.array(img, dtype=np.float32).reshape(1, -1) / 255.0
print(arr.min(), arr.max(), arr.mean())



# Prédiction avec ton réseau
pred_class = nn.predict(arr)[0]

print(f"🧠 Prédiction du modèle : {pred_class}")
