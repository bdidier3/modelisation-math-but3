# Modélisation mathématique (BUT3) : mon rendu

Ce dépôt contient deux parties :

| Dossier | Ce qu'il y a dedans |
|---|---|
| [`tp/`](tp/) | Mes solutions des 3 TP (SVD, marche aléatoire et PageRank, dérivée et descente de gradient). |
| [`projet/`](projet/) | Mon projet perso : **ParkRank**. Est-ce qu'on peut deviner où sera la foule à Europa-Park juste avec le plan ? J'utilise marches aléatoires, PageRank, valeurs propres et arbre couvrant minimal sur le vrai réseau de chemins du parc (OpenStreetMap), et je compare aux vrais temps d'attente (Queue-Times), en tenant compte aussi du débit de chaque attraction. Tout est expliqué dans [`projet/README.md`](projet/README.md). |

Le dossier `archive/projet_logistique/` contient une première idée de projet (régression
logistique et seuil de la descente de gradient) que je n'ai pas gardée comme projet
principal.

## Installer

```bash
pip install -r requirements.txt
```

## Lancer

Les TP :

```bash
cd tp && python3 tp1_svd.py && python3 tp2_marche_aleatoire.py && python3 tp3_gradient_bifurcation.py
```

Le projet :

```bash
cd projet && python3 experiences.py
```

Les graphiques sont enregistrés dans `tp/figures/` et `projet/figures/`.

## Auteur

Nom, groupe, et les autres membres s'il y en a : *à compléter*.
