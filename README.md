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
python tp/tp1_svd.py
python tp/tp2_marche_aleatoire.py
python tp/tp3_gradient_bifurcation.py
```

Le projet :

```bash
python projet/experiences.py
```

Les scripts peuvent être lancés depuis n'importe quel dossier (Windows, macOS ou Linux).
Les graphiques sont enregistrés dans `tp/figures/` et `projet/figures/`.

## Auteur

Baptiste DIDIER, BUT3 Informatique, groupe de TP **B1**. Travail **individuel** : j'ai fait seul les TP et le projet.
