# Vidéo – Descente de gradient, comment les réseaux de neurones apprennent

Chapitre 2, Apprentissage profond  
[lien](https://youtu.be/IHZwWFHWa-w)

**But** : comprendre la descente de gradient, c’est-à-dire la méthode qui permet d’ajuster les poids et biais d’un réseau pour qu’il apprenne à bien prédire.  
**[Retour](notes.md)**  

## 1. Données d’entraînement

* ✅ Bien noté : on entraîne le réseau avec des données dont on connaît déjà la réponse (images de chiffres manuscrits avec leur étiquette).  
* On initialise les **poids** et **biais** aléatoirement.  
* On compare la sortie du réseau avec la vérité → ça donne une **erreur**.  

## 2. Fonction de coût (loss function)

* J’avais écrit “somme des carrés des différences” → oui, ça correspond à la **MSE (Mean Squared Error)** :

$$
C = \frac{1}{n}\sum_i \left(y^{(i)} - \hat{y}^{(i)}\right)^2
$$

* Mais pour la classification (chiffres), on préfère souvent la **cross-entropy**.  

👉 Dans tous les cas, la fonction de coût mesure “à quel point le réseau se trompe”.

* **Faible coût** → bonnes prédictions.  
* **Coût élevé** → mauvaises prédictions.  



## 3. Objectif de l’apprentissage

* ✅ Bien dit dans tes notes : entraîner un réseau = **minimiser la fonction de coût**.  
* Intuition : on a un paysage (la fonction de coût) dans un espace à $n$ dimensions (chaque dimension = un poids ou un biais).  
* L’objectif est de **descendre la pente** pour trouver un minimum → les bons paramètres.  



## 4. Descente de gradient

J’avais noté “appliquer une descente de gradient” → ✅ c’est ça, mais détaillons :

* On calcule la **dérivée de la fonction de coût par rapport à chaque paramètre** :  

$$
\frac{\partial C}{\partial w}, \quad \frac{\partial C}{\partial b}
$$

* Ces dérivées indiquent **dans quelle direction changer les poids et biais** pour réduire l’erreur.  
* Mise à jour des poids (règle générale) :

$$
w \leftarrow w - \eta \cdot \frac{\partial C}{\partial w}, 
\quad 
b \leftarrow b - \eta \cdot \frac{\partial C}{\partial b}
$$

* $\eta$ = **taux d’apprentissage** (learning rate), définit la taille des pas dans la descente.  

👉 Si $\eta$ est trop grand → on saute le minimum.  
👉 Si $\eta$ est trop petit → apprentissage très lent.  



## 5. Résumé de ma compréhension (corrigé)

* ✅ L’apprentissage = utiliser des données connues pour ajuster poids et biais.  
* ✅ On mesure l’erreur avec une fonction de coût.  
* ✅ Minimiser cette erreur revient à descendre dans un paysage de coût (descente de gradient).  
* ❌ Dans mes notes, j’avais dit “voir quels poids et bias ont été utilisés quand le réseau a bon ou faux” → en réalité, ce n’est pas du cas par cas. Le réseau ajuste **tous les paramètres simultanément**, proportionnellement à leur contribution à l’erreur.  
* ❌ J’avais appelé ça “coup” → il faut dire **coût** (fonction de coût).  



## 6. Phrase clé à retenir

**“La descente de gradient ajuste les poids et biais dans la direction où l’erreur diminue le plus vite, afin de minimiser la fonction de coût.”**
