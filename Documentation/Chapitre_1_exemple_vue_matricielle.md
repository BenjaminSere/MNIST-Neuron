## Exemple d’application de la vue matricielle

On a une couche de **2 neurones en entrée** et une couche **3 neurones cachés**.

**Entrées** :  

$$
X =
\begin{bmatrix}
0.5 \\
0.8
\end{bmatrix}
$$

**Poids** :  

$$
W =
\begin{bmatrix}
0.2 & -0.4 \\
0.7 & 0.1 \\
-0.5 & 0.9
\end{bmatrix}
$$

**Biais** :  

$$
b =
\begin{bmatrix}
0.1 \\
-0.3 \\
0.05
\end{bmatrix}
$$

---

### Étape 1 : Pré-activation

On applique la formule :

$$
Z = W X + b
$$

Calcul :

$$
Z =
\begin{bmatrix}
0.2 & -0.4 \\
0.7 & 0.1 \\
-0.5 & 0.9
\end{bmatrix}
\cdot
\begin{bmatrix}
0.5 \\
0.8
\end{bmatrix}
+
\begin{bmatrix}
0.1 \\
-0.3 \\
0.05
\end{bmatrix}
$$

$$
Z =
\begin{bmatrix}
0.2 \times 0.5 + (-0.4) \times 0.8 + 0.1 \\
0.7 \times 0.5 + 0.1 \times 0.8 - 0.3 \\
-0.5 \times 0.5 + 0.9 \times 0.8 + 0.05
\end{bmatrix}
$$

$$
Z =
\begin{bmatrix}
-0.12 \\
0.23 \\
0.47
\end{bmatrix}
$$

---

### Étape 2 : Activation

Si on choisit une **sigmoid** :

$$
A = \sigma(Z) = \frac{1}{1 + e^{-Z}}
$$

Donc :

$$
A =
\begin{bmatrix}
\sigma(-0.12) \\
\sigma(0.23) \\
\sigma(0.47)
\end{bmatrix}
=
\begin{bmatrix}
0.47 \\
0.56 \\
0.62
\end{bmatrix}
$$

---

👉 Résultat final : la couche cachée produit ces activations :  

$$
A =
\begin{bmatrix}
0.47 \\
0.56 \\
0.62
\end{bmatrix}
$$


## Visualisation du calcul en graphe 
[Ouvrir le graphe interactif](exemple_nn.dot)


