
# Vidéo – Mais, c’est quoi un réseau de neurones ?

Chapitre 1, Apprentissage profond
[lien](https://youtu.be/aircAruvnKk)

**But** : comprendre comment fonctionne un réseau de neurones artificiel.  
**[Retour](notes.md)**  


## 1. Qu’est-ce qu’un neurone artificiel ?

* J’avais noté qu’un neurone donne “un nombre entre 0 et 1” → ce n’est vrai que si on utilise une **sigmoid**.
* En réalité, un neurone calcule :
  $$
  z = \sum_i w_i x_i + b, \quad a = \sigma(z)
  $$

  * $(w_i)$ = poids sur les connexions
  * $(b)$ = bias
  * $(\sigma)$ = fonction d’activation (sigmoid, ReLU, …)
  * $(a)$ = sortie du neurone (l’activation)

Donc la sortie **peut être bornée (sigmoid → 0 à 1)** ou non bornée (ReLU → 0 à ∞).



## 2. Organisation en couches

* **Couche d’entrée** : reçoit les données brutes (ex. pixels d’une image).
* **Couches cachées** : transforment l’information via poids + activation.
* **Couche de sortie** : produit la prédiction (ex. chiffre 0–9).

Ma réflexion : “l’activation d’une couche entraîne la suivante” → correct, car les sorties deviennent les entrées de la couche suivante.



## 3. Connexions et poids

* J’avais noté : “valeur neurone + poids arête” → pas exact.
* Correction : **chaque entrée est multipliée par son poids, puis on fait la somme**.
  $$
  z = w_1 x_1 + w_2 x_2 + \dots + b
  $$

Le **bias** ne se soustrait pas, il s’ajoute. Son rôle est de décaler la fonction d’activation (définir un seuil flexible).



## 4. Fonction d’activation

* Sert à rendre le réseau **non linéaire** (sinon, tout le réseau serait juste une grande multiplication).
* Exemples :

  * **Sigmoid** : sort entre 0 et 1 (utile pour proba binaire)
  * **ReLU** : $max(0, z)$, plus efficace pour l’entraînement
  * **Softmax** : normalise les sorties en probabilités pour plusieurs classes



## 5. Vue matricielle (plus compacte)

J’avais essayé d’écrire “matrice des poids fois matrice des neurones + bias” → c’était un peu confus, mais c’est exactement ça :

$$
Z = W X + b, \quad A = \sigma(Z)
$$

* $(X)$ = activations de la couche précédente
* $(W)$ = matrice des poids
* $(b)$ = vecteur des biais
* $(Z)$ = pré-activation
* $(A)$ = activation (sortie de la couche)

👉 Un neurone = un produit scalaire, une couche = une multiplication matrice-vecteur.  
[Exemple d’application de la vue matricielle](Chapitre_1_exemple_vue_matricielle.md)




## 6. Résumé de ma compréhension

* ✅ J’ai bien compris le rôle des couches et l’idée que les activations passent d’une couche à l’autre.
* ✅ J’ai vu que l’ordinateur ajuste les poids et bias automatiquement pendant l’apprentissage.
* ❌ J’avais mal formulé le calcul d’un neurone (on multiplie les entrées par leurs poids, on additionne, on ajoute un bias, puis activation).
* ❌ J’avais confondu “normaliser” et “fonction d’activation”.



## 7. Phrase clé à retenir

**“Un neurone calcule une somme pondérée de ses entrées, ajoute un bias, applique une fonction d’activation, et transmet le résultat à la couche suivante.”**
