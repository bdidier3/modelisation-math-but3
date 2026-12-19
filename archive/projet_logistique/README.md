# Projet : quand est-ce que la descente de gradient arrête de converger ?

**J'entraîne une régression logistique avec ma propre dérivation automatique (les nombres
duaux du TP3), puis je regarde ce qui se passe quand on augmente le pas.**

## La question de départ

Au TP3, on a vu deux choses :

- sur une fonction quadratique, la descente converge seulement si le pas est plus petit que 2/L ;
- sur une petite fonction jouet (x²/2 − x³/3), quand le pas est trop grand, la descente
  n'explose pas tout de suite : elle oscille, puis devient chaotique.

Je voulais savoir si c'est pareil sur un **vrai modèle avec de vraies données**. Mes trois
questions :

1. Où est vraiment la limite du pas pour une régression logistique ? Est-ce que la limite
   « garantie » 2/L est proche de la vraie ?
2. Qu'est-ce qui se passe quand on dépasse cette limite ?
3. Est-ce qu'un mauvais conditionnement ralentit beaucoup la descente, et est-ce que la
   SVD peut aider ?

**Les données** : le jeu *Breast Cancer Wisconsin* (569 tumeurs, 30 mesures par tumeur,
bénigne ou maligne). Il est déjà inclus dans scikit-learn, donc pas de téléchargement.
J'utilise scikit-learn seulement pour **charger** les données et pour **comparer** mon
résultat à la fin (partie 8). Tout le reste est codé à la main, sans bibliothèque toute faite.

## Lancer le projet

```bash
pip install -r requirements.txt     # depuis la racine du dépôt
python archive/projet_logistique/experiences.py   # environ 1 min 30, les graphiques vont dans figures/
```

## Les fichiers

| Fichier | Ce qu'il fait |
|---|---|
| `autodiff.py` | Les nombres duaux du TP3, mais qui marchent avec des tableaux numpy (avec `@`, `sum`, `mean`). Plus les fonctions de base (exp, log...) et le calcul du gradient. |
| `modele.py` | La régression logistique : la fonction de perte (écrite une seule fois, elle marche avec des nombres normaux **et** avec des duaux), le gradient et la hessienne calculés à la main pour vérifier, la puissance itérée du TP1, la descente de gradient et la méthode de Newton. |
| `experiences.py` | Les 8 expériences ci-dessous, dans l'ordre. |

**Le modèle** : f(w) = moyenne des log(1 + e^(−yᵢ xᵢ·w)) + λ/2 ‖w‖², avec λ = 0,01. Je ne
pénalise pas le biais. J'ai ajouté le terme λ pour qu'il y ait un seul minimum. Sans lui, si
les données sont presque séparables, ‖w‖ partirait à l'infini et il n'y aurait pas de
« bonne réponse » à atteindre.

J'ai coupé les données en 80 % pour l'entraînement et 20 % pour le test (tirage fixé avec
la graine 0). La normalisation est calculée **seulement sur la partie entraînement**, pour
ne pas tricher avec le test.

---

## Résultats

### 1. Est-ce que mes duaux calculent le bon gradient ? Oui, sauf à un endroit

| Comparaison avec le gradient calculé à la main | Écart relatif |
|---|---|
| Mes duaux (en un point au hasard) | 5,8·10⁻¹⁶ |
| Différences finies (meilleur pas trouvé au TP3) | 1,0·10⁻¹⁰ |

Les duaux sont précis jusqu'à la limite de la machine. Par contre, seulement 6 valeurs sur
31 sont **exactement** identiques au bit près. C'est normal : les deux calculs sont les
mêmes en maths, mais l'ordinateur ne fait pas les opérations dans le même ordre (comme dans
l'exercice 3.1 du TP3).

**Un bug que je n'avais pas vu venir.** Dans ma première version, j'avais écrit softplus
log(1 + eᵗ) sous la forme max(t, 0) + log(1 + e^−|t|), pour éviter les débordements. Le
problème, c'est qu'au départ w = 0, toutes les marges valent exactement 0. Et en 0, |t| et
max(t, 0) ont un « coin ». Mon code prend la dérivée de ces coins égale à 0, donc il trouve
softplus'(0) = 0 alors que la vraie valeur est 1/2 :

```
en w = 0, softplus composé   : ‖∇ duaux − ∇ main‖ = 1.394   <- le gradient est complètement nul
BFGS avec ce gradient : « Optimization terminated successfully. » après 0 itération, f = 0.6931
```

scipy dit que tout s'est bien passé alors qu'il n'a pas bougé du tout. La perte reste à
log 2, c'est-à-dire autant qu'en répondant au hasard. C'est exactement le genre de piège des
encadrés « L'IA vous le donne en trois secondes » : pas d'erreur, un message de succès, et un
résultat faux. Ces coins ne concernent presque aucun point, mais justement, le point de
départ w = 0 tombe pile dessus.

**Ma correction** : softplus devient une fonction de base avec sa propre règle de dérivée
(softplus' = σ). J'ai gardé l'ancienne version dans `autodiff.softplus_compose` pour qu'on
puisse refaire l'expérience.

### 2. Combien coûte le calcul du gradient avec les duaux

| Nombre de variables p | 10 | 31 | 100 | 300 |
|---|---|---|---|---|
| Duaux comparés à la formule à la main | 41 fois plus lent | 130 fois | 286 fois | 655 fois |

En gros, ça grandit comme p (pente autour de 0,8 à 0,9 en échelle log selon les essais).
C'est logique : avec les duaux, il faut refaire un calcul complet pour chaque variable. Les
temps changent un peu à chaque lancement, il faut surtout regarder l'ordre de grandeur.

Pour 31 variables ça va. Pour des millions de paramètres ce serait impossible, et c'est pour
ça que PyTorch et JAX utilisent un autre mode (le **mode inverse**, ou rétropropagation), qui
coûte un seul passage quel que soit p. Je ne l'ai pas codé.

### 3. Le conditionnement des données

| | σ_max (puissance itérée) | κ(X) | L garanti | 2/L |
|---|---|---|---|---|
| données brutes | 2,754·10⁴ (5 itérations) | **1,5·10⁶** | 4,2·10⁵ | 4,8·10⁻⁶ |
| données normalisées | 76,26 (21 itérations) | 326 | 3,2 | 0,624 |

La puissance itérée du TP1 trouve la même valeur que `np.linalg.svd` (écart de 10⁻¹⁵). Dans
les données brutes, les mesures vont de 0,001 à 4254. Une seule colonne (la surface de la
tumeur) écrase toutes les autres, donc le pas autorisé est minuscule : 5·10⁻⁶.

### 4. Le minimum et la courbure au minimum

La méthode de Newton trouve le minimum w* avec un gradient de 10⁻¹⁷, et le modèle a
96,5 % de bonnes réponses sur le test. Au minimum, la hessienne H* a une plus grande valeur
propre de 0,231 et une plus petite de 0,00965, donc κ(H*) = 24.

Pour trouver la plus petite valeur propre, j'ai utilisé une astuce : la puissance itérée sur
λmax·I − H donne λmax − λmin. Ça marche, mais il faut 6 893 itérations, contre seulement 23
pour la plus grande. La raison : la vitesse de la puissance itérée dépend de l'écart entre
les deux plus grandes valeurs propres, et ici cet écart est tout petit. C'est une limite de
la méthode du TP1 qu'on ne voyait pas sur la photo.

### 5. La vraie limite du pas est 14 fois plus loin que la limite garantie (le résultat principal)

| Limite | Valeur |
|---|---|
| 2/L (garantie partout) | 0,624 |
| 2/λmax(H*) (calculée au minimum) | 8,649 |
| **mesurée en cherchant par dichotomie** | **8,659** (écart de 0,1 % avec la ligne au-dessus) |
| 2/λ (là où la pénalité seule fait exploser w) | 200 |

Pour calculer L, on suppose que σ(1 − σ) peut valoir 1/4, ce qui revient à dire qu'aucune
tumeur n'est bien classée. Mais au minimum, la plupart des tumeurs sont classées avec une
grosse marge, donc σ(1 − σ) est presque 0, et la vraie courbure est 14 fois plus petite.
**La limite qui compte vraiment, c'est la courbure au minimum, pas la pire courbure
possible.** La borne 2/L reste juste, mais elle est beaucoup trop prudente.

Pourquoi j'ai mesuré 8,659 et pas exactement 8,649 ? Juste au-dessus de la limite, la
descente tourne sur un cycle de 2 points très proches l'un de l'autre. Mon test « f − f* <
10⁻⁹ » ne voit pas la différence. Comme au TP3, compter ne suffit pas à savoir si on est
« presque arrivé » ou si on n'arrivera jamais.

Ce qui se passe quand on dépasse la limite (en multiples de 2/λmax(H*)) :

| Pas | Ce qu'on observe |
|---|---|
| 0,99 | ça converge |
| 1,01 | cycle de 2 : la perte alterne entre deux valeurs |
| entre 1,2 et 3 | chaos : 200 valeurs différentes sur 200 |
| 6 | seulement 6 valeurs différentes : une « fenêtre » régulière au milieu du chaos |
| 23 (pas ≈ 199) | ça explose, alors qu'on est encore juste sous 2/λ = 200 |

![bifurcation](figures/bifurcation_logistique.png)

On retrouve exactement ce qu'on avait vu au TP3 (point fixe, puis doublements de période,
puis chaos, avec des fenêtres régulières), mais cette fois sur un vrai modèle.

Pourquoi ça n'explose pas avant 200 ? Parce que le gradient de la partie logistique est
**borné** (σ est toujours entre 0 et 1). Le seul terme qui peut faire grossir w très vite,
c'est la pénalité λw, et elle ne le fait qu'au-delà de 2/λ. Entre 8,6 et 200, il y a donc
une zone 23 fois plus large que la zone où ça converge, où la descente ne converge pas mais
ne donne **aucune alerte**. Ça explose un peu avant 200 parce que, loin de l'origine, les
données ajoutent encore un peu de courbure en plus de λ.

**Limite de ce graphique** : w a 31 dimensions, et je n'en montre qu'une seule (la direction
la plus « raide » de H*). C'est une coupe, pas toute l'histoire.

### 6. Combien coûte un mauvais conditionnement

| Données | Nombre d'itérations (pas 1/L) pour avoir f − f* < 10⁻⁸ |
|---|---|
| brutes (κ = 1,5·10⁶) | jamais en 20 000 (il reste encore 0,105) |
| normalisées (κ = 326) | 1 570 |
| blanchies avec la SVD (κ(X) = 1) | 74 |

![convergence](figures/convergence_conditionnement.png)

Normaliser les données, ce n'est pas juste « pour faire propre » : sans ça, la descente ne
fait presque rien.

**Une erreur que j'ai faite au début** : j'avais écrit que les données blanchies (on
remplace X par U√n) étaient « le même problème, juste mieux présenté ». C'est faux. La
pénalité λ‖w‖² ne s'applique plus aux mêmes coefficients, donc ce n'est plus le même
problème : f* = 0,165 au lieu de 0,093, et 94,7 % de bonnes réponses au lieu de 96,5 %. Le
blanchiment va plus vite, mais vers **une autre réponse**. Pour accélérer sans changer le
problème, il faudrait modifier le pas, pas les données.

### 7. Combien de directions de la SVD faut-il garder ?

| k | énergie gardée | bonnes réponses sur le test |
|---|---|---|
| 1 | 0,43 | 0,912 |
| 3 | 0,72 | 0,939 |
| 5 | 0,84 | **0,965** |
| 11 | 0,95 (la règle des 95 %) | 0,965 |
| 30 | 1,00 | 0,965 |

![svd](figures/svd_tronquee.png)

La règle « garder 95 % de l'énergie » dit de prendre k = 11, mais 5 directions suffisent
déjà. En y réfléchissant, c'est logique : l'énergie mesure ce qui **change beaucoup** dans
les données, pas ce qui **sépare** les tumeurs bénignes des malignes. La SVD ne regarde
jamais la réponse y. En bonus, garder moins de directions améliore le conditionnement
(κ ≈ 4 pour k = 5, contre 326 pour k = 30), donc la descente va plus vite.

**Limite** : le test ne contient que 114 tumeurs, donc une erreur de plus ou de moins change
le score de 0,9 point. La différence entre 0,956 (k = 7) et 0,965 ne veut **rien dire**.
Pour conclure vraiment, il faudrait faire une validation croisée.

### 8. Comparaison avec les bibliothèques

| Méthode | Résultat |
|---|---|
| BFGS (scipy) avec **mon** gradient par duaux | 50 itérations, ‖w − w*‖ = 8,5·10⁻⁴ (avec la tolérance par défaut de scipy) |
| Ma descente avec un pas de 1/L | 1 570 itérations |
| scikit-learn `LogisticRegression(C = 1/(nλ))` | écart relatif avec mon w* : 2,7·10⁻⁷, même score sur le test |

Mon modèle donne le même résultat que scikit-learn à 3·10⁻⁷ près. Il a fallu trouver le bon
réglage : scikit-learn minimise ½‖w‖² + C × (somme des pertes), et moi moyenne des pertes +
λ/2‖w‖². Les deux sont pareils si C = 1/(nλ).

---

## Ce que je retiens, et ce que je n'ai pas fait

- La limite 2/L est **sûre mais 14 fois trop prudente** ici. La vraie limite est 2/λmax(H*),
  mais on ne peut la calculer qu'une fois qu'on a déjà trouvé le minimum.
- Quand le pas est trop grand, une régression logistique n'explose pas : elle **bifurque**,
  comme la suite logistique. Si la courbe de perte oscille sans exploser, c'est sûrement que
  le pas est trop grand, pas que le modèle « apprend mal ».
- La dérivation automatique est exacte **sauf sur les coins des fonctions pas lisses**, et
  le point de départ w = 0 tombe justement sur un coin.
- **Pas fait** : le mode inverse (rétropropagation), une validation croisée pour la partie 7,
  un pas qui s'adapte tout seul (recherche linéaire), et l'effet du choix de λ sur tous ces
  résultats.

## Utilisation de l'IA

J'ai utilisé Claude Code (Anthropic) pour écrire la plus grande partie du code et ce README.

Ce projet est une **première idée que je n'ai pas gardée** : j'ai choisi de faire ParkRank
(dossier `projet/`) à la place. Je l'ai laissé ici pour montrer la piste explorée, mais je
ne l'ai pas retravaillé, et ce n'est pas lui qu'il faut noter.
