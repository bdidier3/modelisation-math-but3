"""TP1 - Ce qu'une matrice sait faire : la SVD (décomposition en valeurs singulières).

Idée centrale : une matrice A = somme de "couches" de rang 1, pondérées par des
valeurs singulières décroissantes. Garder les k plus grosses couches = meilleure
approximation de rang k (théorème d'Eckart-Young).
"""
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre : on sauvegarde les figures en PNG
import matplotlib.pyplot as plt
import matplotlib.cbook as cbook
from PIL import Image

# Chemin absolu : le script marche quel que soit le dossier d'où on le lance.
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "")
os.makedirs(FIG, exist_ok=True)
# Sous Windows, la console n'est pas toujours en UTF-8 : sans ça, afficher π ou λ plante.
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- Étape 1
# Une image en niveaux de gris EST une matrice (lignes x colonnes d'intensités 0..255).
with cbook.get_sample_data("grace_hopper.jpg") as f:
    A = np.asarray(Image.open(f).convert("L"), dtype=float)
m, n = A.shape
print("forme :", A.shape, "| intensités", A.min(), "à", A.max())
plt.imshow(A, cmap="gray"); plt.axis("off"); plt.savefig(FIG + "tp1_image.png"); plt.close()

# Rang = nb de lignes indépendantes. Ici maximal (512) : aucune compression EXACTE possible.
print("rang :", np.linalg.matrix_rank(A), "/ max", min(A.shape))

# ---------------------------------------------------------------- Étape 2
# SVD : A = U @ diag(S) @ Vt.   ATTENTION : numpy renvoie Vt (déjà transposée), pas V !
U, S, Vt = np.linalg.svd(A, full_matrices=False)
print("U", U.shape, "S", S.shape, "Vt", Vt.shape)

plt.semilogy(S); plt.xlabel("indice"); plt.ylabel("valeur singulière")
plt.title("Spectre : décroît de 4 ordres de grandeur")
plt.savefig(FIG + "tp1_spectre.png"); plt.close()

# "Énergie" = somme des carrés des valeurs singulières. Les premières couches portent l'essentiel.
energie = np.sum(S ** 2)
for k in [1, 10, 50]:
    print(f"énergie des {k:3d} premières couches : {np.sum(S[:k]**2)/energie:.4f}")

# ---------------------------------------------------------------- Étape 3
def reconstruire(k):
    """Garde seulement les k premières couches : U[:, :k] diag(S[:k]) Vt[:k, :]."""
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]

fig, axes = plt.subplots(1, 4, figsize=(12, 4))
for ax, k in zip(axes, [1, 5, 20, 100]):
    ax.imshow(reconstruire(k), cmap="gray"); ax.set_title(f"k = {k}"); ax.axis("off")
plt.savefig(FIG + "tp1_reconstruction.png"); plt.close()

# Eckart-Young : l'erreur de la troncature se LIT dans les valeurs singulières jetées,
# sans rien reconstruire : ||A - A_k||_F = sqrt(somme des S[i]^2 pour i >= k).
norme = np.linalg.norm(A, "fro")
for k in [1, 5, 10, 20, 50, 100, 200]:
    mesuree = np.linalg.norm(A - reconstruire(k), "fro") / norme
    theorique = np.sqrt(np.sum(S[k:] ** 2)) / norme
    print(f"k={k:4d}  mesurée {mesuree:.4f}  théorique {theorique:.4f}")

# Piège classique : écrire Vt.T au lieu de Vt. Pas d'erreur Python, mais résultat faux !
faux = U[:, :20] @ np.diag(S[:20]) @ Vt.T[:20, :]
print(f"erreur (faux, Vt.T) : {np.linalg.norm(A-faux,'fro')/norme:.4f}"
      f" | (bon) : {np.linalg.norm(A-reconstruire(20),'fro')/norme:.4f}")

# ---------------------------------------------------------------- Étape 4
# Stocker A_k = k colonnes de U + k valeurs + k lignes de Vt = k*(m+n+1) nombres.
# Ça ne compresse que si c'est < m*n.
seuil = (m * n) / (m + n + 1)
print(f"k* (au-delà, on stocke PLUS que l'image) = {seuil:.1f}")
erreurs = np.sqrt(np.cumsum(S[::-1] ** 2)[::-1]) / norme    # erreur relative pour chaque k
for cible in [0.10, 0.05, 0.01]:
    k = int(np.argmax(erreurs < cible))
    print(f"erreur < {cible:.0%} dès k={k:3d}  (stockage = {k*(m+n+1)/(m*n):.2f} de l'original)")
# Conclusion : une photo n'est PAS de rang faible -> SVD = mauvais compresseur d'images.

# ---------------------------------------------------------------- Étape 5
# Rang EXACT = fragile (binaire). Rang EFFECTIF (lu dans le spectre) = robuste.
g = np.random.default_rng(0)
B = g.normal(size=(200, 3)) @ g.normal(size=(3, 150))     # rang exactement 3
bruit = g.normal(scale=0.5, size=(200, 150))
for nom, M in [("sans bruit", B), ("avec bruit", B + bruit)]:
    s = np.linalg.svd(M, compute_uv=False)
    print(f"{nom:11s}: 6 premières {s[:6].round(1)}  rang calculé {np.linalg.matrix_rank(M)}")
s_b = np.linalg.svd(B + bruit, compute_uv=False)
print("rapports s[i]/s[i+1] :", (s_b[:6] / s_b[1:7]).round(2), "<- saut net après la 3e")

# ---------------------------------------------------------------- Étape 6
# Si on ne veut que la PLUS GRANDE valeur singulière, inutile de tout calculer :
# puissance itérée = multiplier un vecteur au hasard par A^T A jusqu'à ce qu'il s'aligne.
def puissance_iteree(M, iterations=100, graine=0):
    v = np.random.default_rng(graine).normal(size=M.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iterations):
        v = M.T @ (M @ v)          # applique A^T A
        v /= np.linalg.norm(v)     # on renormalise pour éviter l'explosion
    return np.linalg.norm(M @ v)   # = sigma_1

t = time.perf_counter(); np.linalg.svd(A, full_matrices=False); t_svd = time.perf_counter() - t
t = time.perf_counter(); s1 = puissance_iteree(A);               t_pi = time.perf_counter() - t
print(f"svd complet {t_svd*1000:.0f} ms | puissance itérée {t_pi*1000:.0f} ms | "
      f"sigma1 exact {S[0]:.4f} vs {s1:.4f}")
for it in [1, 5, 10, 50]:
    print(f"{it:3d} itérations : écart relatif {abs(puissance_iteree(A, it)-S[0])/S[0]:.1e}")

# Application réseaux de neurones (LoRA) : couche 768x768 pleine vs produit de rang 8.
plein, rang8 = 768 * 768, 8 * (768 + 768)
print(f"couche pleine {plein} params | rang 8 : {rang8} | ratio {rang8/plein:.4f}")
