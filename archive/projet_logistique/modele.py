"""Régression logistique avec pénalité : perte, gradient, hessienne, et calcul de L.

Perte (y ∈ {-1, +1}, dernière colonne de X = 1 pour le biais, biais non pénalisé) :
    f(w) = moyenne_i softplus(-y_i · x_i·w)  +  λ/2 · Σ_j masque_j · w_j²
"""
import numpy as np
from autodiff import softplus as softplus_primitive


def sigmoide(t):
    """σ(t) = 1/(1+e^-t) sous une forme qui ne déborde jamais."""
    return 0.5 * (1.0 + np.tanh(0.5 * t))


class Logistique:
    def __init__(self, X, y, lam, softplus=softplus_primitive):
        self.X, self.y, self.lam = X, y, lam
        self.softplus = softplus                    # remplaçable, pour la démonstration du piège
        self.n, self.p = X.shape
        self.masque = np.ones(self.p)
        self.masque[-1] = 0.0                       # on ne pénalise pas le biais

    def perte(self, w):
        """Écrite une seule fois, elle marche avec des nombres normaux ET avec des duaux."""
        marges = -self.y * (self.X @ w)
        return self.softplus(marges).mean() + self.lam / 2 * (self.masque * w ** 2).sum()

    def gradient_analytique(self, w):
        """Calculé à la main : Xᵀ(-y σ(-y Xw))/n + λ masque w. Sert à vérifier les duaux."""
        marges = -self.y * (self.X @ w)
        return self.X.T @ (-self.y * sigmoide(marges)) / self.n + self.lam * self.masque * w

    def hessienne(self, w):
        """H = Xᵀ D X / n + λ diag(masque), avec D = σ(1-σ) ∈ ]0, 1/4]."""
        s = sigmoide(self.X @ w)
        return (self.X.T * (s * (1 - s))) @ self.X / self.n + self.lam * np.diag(self.masque)

    def constante_L_globale(self, sigma_max):
        """Courbure maximale possible, vraie PARTOUT : σ(1-σ) ≤ 1/4, donc L ≤ σ_max(X)²/(4n) + λ."""
        return sigma_max ** 2 / (4 * self.n) + self.lam


def puissance_iteree(appliquer, dim, iterations=500, tol=1e-13, graine=0):
    """Plus grande valeur propre d'un opérateur symétrique positif (méthode du TP1).

    `appliquer(v)` renvoie M v : on n'a jamais besoin de former M explicitement.
    Renvoie (valeur propre, nombre d'itérations utilisées).
    """
    v = np.random.default_rng(graine).normal(size=dim)
    v /= np.linalg.norm(v)
    estimation = 0.0
    for k in range(1, iterations + 1):
        Mv = appliquer(v)
        nouvelle = v @ Mv                           # quotient de Rayleigh
        v = Mv / np.linalg.norm(Mv)
        if abs(nouvelle - estimation) <= tol * abs(nouvelle):
            return nouvelle, k
        estimation = nouvelle
    return estimation, iterations


def plus_petite_valeur_propre(M, lam_max, **kw):
    """Astuce : la plus grande valeur propre de (λmax I - M) vaut λmax - λmin.
    Donc avec la puissance itérée on trouve aussi λmin, sans inverser M."""
    decale, k = puissance_iteree(lambda v: lam_max * v - M @ v, M.shape[0], **kw)
    return lam_max - decale, k


def descente(gradient, w0, pas, iterations, perte=None):
    """w ← w - η ∇f(w). Renvoie le point final et l'historique de la perte."""
    w = np.array(w0, dtype=float)
    historique = []
    for _ in range(iterations):
        w = w - pas * gradient(w)
        if perte is not None:
            historique.append(perte(w))
        if not np.all(np.isfinite(w)):
            break
    return w, np.array(historique)


def newton(modele, w0, iterations=20):
    """Méthode de Newton : w ← w - H⁻¹ ∇f. Sert à trouver le vrai minimum w* très précisément."""
    w = np.array(w0, dtype=float)
    for _ in range(iterations):
        w = w - np.linalg.solve(modele.hessienne(w), modele.gradient_analytique(w))
    return w
