"""Dérivation automatique avec les nombres duaux, version numpy.

C'est la classe Dual du TP3, mais `valeur` et `derivee` peuvent être des TABLEAUX.
Un Dual(w, v) veut dire w + v·ε : on garde en même temps le point w et une direction v,
et chaque opération calcule aussi la dérivée dans la direction v.
Pour avoir tout le gradient (p variables), il faut donc refaire le calcul p fois,
une fois par variable. On mesure ce coût dans experiences.py.
"""
import numpy as np


class Dual:
    # Dit à numpy de ne pas toucher aux Dual : comme ça, `tableau * Dual` appelle
    # Dual.__rmul__. Sans cette ligne, numpy essaierait de faire le calcul lui-même
    # case par case et donnerait n'importe quoi sans prévenir.
    __array_ufunc__ = None

    def __init__(self, valeur, derivee=None):
        self.valeur = np.asarray(valeur, dtype=float)
        self.derivee = (np.zeros_like(self.valeur) if derivee is None
                        else np.asarray(derivee, dtype=float))

    @staticmethod
    def _promouvoir(x):
        """Une constante (float ou tableau) est un dual de dérivée nulle."""
        return x if isinstance(x, Dual) else Dual(x)

    # --- opérations : chacune applique sa règle de dérivation ------------------------
    def __add__(self, o):
        o = Dual._promouvoir(o)
        return Dual(self.valeur + o.valeur, self.derivee + o.derivee)
    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.valeur, -self.derivee)

    def __sub__(self, o):
        return self + (-Dual._promouvoir(o))

    def __rsub__(self, o):
        return Dual._promouvoir(o) - self

    def __mul__(self, o):                                   # (uv)' = u'v + uv'
        o = Dual._promouvoir(o)
        return Dual(self.valeur * o.valeur,
                    self.derivee * o.valeur + self.valeur * o.derivee)
    __rmul__ = __mul__

    def __truediv__(self, o):                               # (u/v)' = (u'v - uv') / v²
        o = Dual._promouvoir(o)
        return Dual(self.valeur / o.valeur,
                    (self.derivee * o.valeur - self.valeur * o.derivee) / o.valeur ** 2)

    def __rtruediv__(self, o):
        return Dual._promouvoir(o) / self

    def __pow__(self, n):                                   # (u^n)' = n u^(n-1) u'
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __matmul__(self, o):                                # (U @ V)' = U' @ V + U @ V'
        o = Dual._promouvoir(o)
        return Dual(self.valeur @ o.valeur,
                    self.derivee @ o.valeur + self.valeur @ o.derivee)

    def __rmatmul__(self, o):                               # cas X @ w, X constante
        return Dual._promouvoir(o) @ self

    # --- somme et moyenne : la dérivée d'une somme est la somme des dérivées ----------
    def sum(self):
        return Dual(self.valeur.sum(), self.derivee.sum())

    def mean(self):
        return Dual(self.valeur.mean(), self.derivee.mean())

    def __repr__(self):
        return f"Dual({self.valeur} + {self.derivee}·ε)"


# --- fonctions élémentaires : acceptent un Dual OU un tableau ordinaire ---------------
# Comme ça, la même fonction de perte marche avec des nombres normaux ET avec des duaux.
def exp(x):
    if isinstance(x, Dual):
        e = np.exp(x.valeur)
        return Dual(e, e * x.derivee)
    return np.exp(x)


def log1p(x):                                               # (log(1+u))' = u' / (1+u)
    if isinstance(x, Dual):
        return Dual(np.log1p(x.valeur), x.derivee / (1.0 + x.valeur))
    return np.log1p(x)


def valeur_absolue(x):                                      # |u|' = signe(u) u'
    if isinstance(x, Dual):
        return Dual(np.abs(x.valeur), np.sign(x.valeur) * x.derivee)
    return np.abs(x)


def partie_positive(x):                                     # max(u, 0)' = [u > 0] u'
    if isinstance(x, Dual):
        return Dual(np.maximum(x.valeur, 0.0), (x.valeur > 0) * x.derivee)
    return np.maximum(x, 0.0)


def softplus_compose(t):
    """log(1 + e^t) composé à partir des primitives : max(t,0) + log(1 + e^-|t|).

    Ne déborde jamais, MAIS donne une mauvaise dérivée en t = 0 : |t| et max(t,0) ont
    un coin en 0, mon code prend leur dérivée égale à 0, et on obtient softplus'(0) = 0
    au lieu de 1/2. Je la garde exprès pour montrer le bug : voir README, partie 1.
    """
    return partie_positive(t) + log1p(exp(-valeur_absolue(t)))


def _sigmoide(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))


def softplus(t):
    """log(1 + e^t) avec sa propre règle de dérivée : softplus' = σ. Plus de coin, plus de bug."""
    if isinstance(t, Dual):
        return Dual(softplus_compose(t.valeur), _sigmoide(t.valeur) * t.derivee)
    return softplus_compose(t)


def gradient(fonction, w):
    """Gradient complet avec les duaux : un calcul par variable."""
    w = np.asarray(w, dtype=float)
    grad = np.empty_like(w)
    direction = np.zeros_like(w)
    for i in range(w.size):
        direction[i] = 1.0
        grad[i] = fonction(Dual(w, direction)).derivee
        direction[i] = 0.0
    return grad
