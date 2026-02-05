### Objectif

* Charger les données d’entraînement : 50 000 images 28×28 (784 pixels/img).
* Accès rapide et efficace à toutes les images.
* Définir le poids de chaque pixel, valeur entre 0 et 1.
* Réfléchir à comment implémenter la représentation des arêtes et les poids avec le calcul matriciel.
* entrainer le réseau 

### Fait

- Chargement des données d’entraînement : 50 000 images 28×28 (784 pixels par image).  
  > Parcours complet du dataset : **0,024 s**  
  Temps moyen par image : **0,000484 ms**

  **Librairies utilisées**  
  > `gzip` : décompression du fichier MNIST compressé `.pkl.gz`.  
  > `pickle` : désérialisation du contenu du fichier (images et labels).  
  > `numpy` : manipulation et stockage efficace des images en mémoire.  
  > `pathlib` : gestion portable des chemins de fichiers.  
  > `time` : mesure précise du temps d’accès aux éléments du dataset.

  **Logique du code**  
  1. **Chargement du dataset**  
     > Vérifie si un cache compressé `.npz` existe pour un chargement rapide.  
     Sinon, ouvre le fichier gzip, désérialise les données avec pickle, reshape les images en tableaux 28×28, puis crée le cache `.npz`.

  2. **Cache mémoire global**  
     > La première instance du dataset est conservée en mémoire.  
     > Les instances suivantes réutilisent ce cache, évitant tout rechargement.

  3. **Accès aux images et labels**  
     > Chaque image est récupérable via son index, retournant `(index, image, label)`.  
     > Le dataset est “subscriptable” (`dataset[i]`) pour un accès simple et direct.

- Définir le poids de chaque pixel, valeur entre 0 et 1.
  
    Il vaut mieux stocker les images aplaties et normalisées (clair → 1) pour les utiliser directement dans le réseau.
    img = contient les valeurs des pixels normalisées entre 0 et 4
    donc on a maintenant un dataset avec index, img, label

   # W : (10, 784) → 10 neurones, 784 entrées chacune

   # X : (50000, 784) → 50 000 images, 784 features par image

   # X.T : (784, 50000) → transpose pour faire le produit

   # Z = W @ X.T + b → (10, 50000) → activations de 10 neurones pour chaque image



