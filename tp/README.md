# Mes solutions des TP

Chaque script fait toutes les étapes et tous les exercices du TP, avec des commentaires.
Il affiche les valeurs qu'on peut comparer aux « résultats attendus » de l'énoncé. Les
graphiques sont enregistrés dans `figures/`.

| Script | TP | Ce qu'il faut regarder |
|---|---|---|
| `tp1_svd.py` | TP1 : ce qu'une matrice sait faire | L'erreur mesurée est la même que l'erreur prévue par la théorie. Au-delà de k = 276, la « compression » prend plus de place que l'image. Avec du bruit, le rang passe à 150 mais le spectre montre qu'il y a en fait 3 vraies directions. La puissance itérée trouve la même plus grande valeur singulière bien plus vite que la SVD complète (40 à 150 fois plus vite selon les lancements). |
| `tp2_marche_aleatoire.py` | TP2 : la marche aléatoire | La marche oublie d'où elle est partie. Une page sans lien fait « fuir » la probabilité. Mon PageRank donne le même résultat que networkx (écart de 4·10⁻¹³). Si on normalise par colonnes, le classement est faux sans aucune erreur. Entropie : 4,64 puis 3,98 puis 2,93 bits par caractère. |
| `tp3_gradient_bifurcation.py` | TP3 : dériver, descendre, diverger | Les nombres duaux donnent exactement la bonne dérivée. Le pas doit rester sous 2/L. Au-delà, on a des bifurcations et du chaos, comme la suite logistique. J'ai aussi fait le piège du « mauvais point de départ », qui donne un cycle de 2 au lieu de 4. |

Le carnet `tp1_carnet_seance.ipynb` est celui que j'ai commencé en séance pour le TP1 (étape 1).
La version complète du TP1 est dans `tp1_svd.py`.
