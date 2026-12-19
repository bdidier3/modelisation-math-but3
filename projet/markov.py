"""Marches aléatoires et PageRank, codés à partir de la définition (comme au TP2).

Convention du TP2 : P[i, j] = probabilité d'aller de i vers j, donc CHAQUE LIGNE somme à 1,
et une loi de probabilité v évolue en v ← v @ P.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def normaliser_lignes(M):
    """Divise chaque ligne par sa somme. Une ligne nulle reste nulle (c'est un « puits »)."""
    if sp.issparse(M):
        s = np.asarray(M.sum(axis=1)).ravel()
        inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
        return sp.diags(inv) @ M
    s = M.sum(axis=1, keepdims=True)
    return np.divide(M, s, out=np.zeros_like(M, dtype=float), where=s > 0)


def pas_de_marche(v, P):
    """Un pas de marche : v @ P. Pour une matrice creuse, on calcule Pᵀ v (même chose)."""
    return P.T @ v if sp.issparse(P) else v @ P


def pagerank(P, amortissement=0.85, perso=None, tol=1e-12, iterations_max=100_000):
    """PageRank par puissance itérée : π ← d·π P + (fuite des puits + 1 - d)·perso.

    - perso : le vecteur de personnalisation (où les visiteurs « réapparaissent »). Uniforme par défaut.
    - Si une ligne de P est nulle (puits), la masse qui s'y perd est renvoyée vers perso :
      c'est la façon classique de garder une loi de probabilité (somme = 1).
    Renvoie (π, nombre d'itérations).
    """
    n = P.shape[0]
    perso = np.ones(n) / n if perso is None else np.asarray(perso, float) / np.sum(perso)
    pi = perso.copy()
    for k in range(1, iterations_max + 1):
        suivant = amortissement * pas_de_marche(pi, P)
        suivant += (1.0 - suivant.sum()) * perso          # tout ce qui manque repart via perso
        if np.abs(suivant - pi).sum() < tol:
            return suivant, k
        pi = suivant
    return pi, iterations_max


def pagerank_systeme(P, amortissement=0.85, perso=None):
    """Même PageRank, mais en résolvant le système linéaire (I - d Pᵀ) π = (1 - d) perso.

    Valable quand P n'a pas de puits. Sert à comparer « méthode itérative » et « solveur direct »,
    et à mesurer le conditionnement de I - d Pᵀ.
    """
    n = P.shape[0]
    perso = np.ones(n) / n if perso is None else np.asarray(perso, float) / np.sum(perso)
    if sp.issparse(P):
        A = sp.identity(n, format="csc") - amortissement * P.T.tocsc()
        pi = spsolve(A, (1 - amortissement) * perso)
    else:
        pi = np.linalg.solve(np.eye(n) - amortissement * P.T, (1 - amortissement) * perso)
    return pi / pi.sum()


def loi_stationnaire(P, tol=1e-13, iterations_max=1_000_000, paresseuse=True):
    """Distribution stationnaire π = π P par puissance itérée, SANS téléportation.

    paresseuse=True utilise (I + P)/2 : même π, mais ça marche aussi si le graphe est
    biparti (sinon la marche peut osciller entre deux groupes de points et ne jamais converger).
    """
    n = P.shape[0]
    pi = np.ones(n) / n
    for k in range(1, iterations_max + 1):
        suivant = pas_de_marche(pi, P)
        if paresseuse:
            suivant = 0.5 * (pi + suivant)
        if np.abs(suivant - pi).sum() < tol:
            return suivant, k
        pi = suivant
    return pi, iterations_max


def modele_gravite(distances, attractivite, portee):
    """Choix de la prochaine attraction : P[i, j] ∝ attractivité_j · exp(-distance_ij / portée).

    Plus une attraction est attirante et proche, plus on a de chances d'y aller ensuite.
    On ne refait pas tout de suite la même attraction (P[i, i] = 0).
    portee = inf veut dire que la distance ne compte pas.
    """
    poids = np.asarray(attractivite, float)[None, :] * np.ones_like(distances)
    if np.isfinite(portee):
        poids = poids * np.exp(-distances / portee)
    np.fill_diagonal(poids, 0.0)
    return normaliser_lignes(poids)


def distance_variation_totale(p, q):
    """½ Σ |p - q| : 0 si les deux lois sont identiques, 1 si elles n'ont rien en commun."""
    return 0.5 * np.abs(p - q).sum()
