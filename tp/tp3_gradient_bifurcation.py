"""TP3 - Dériver, descendre, diverger.

Idée centrale : (1) une dérivée numérique est toujours imprécise ; (2) les nombres duaux
donnent la dérivée EXACTE ; (3) on s'en sert pour la descente de gradient ; (4) un pas trop
grand fait diverger ; (5) entre les deux, la descente peut osciller puis devenir chaotique.
"""
import os
import sys
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Chemin absolu : le script marche quel que soit le dossier d'où on le lance.
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "")
os.makedirs(FIG, exist_ok=True)
# Sous Windows, la console n'est pas toujours en UTF-8 : sans ça, afficher π ou λ plante.
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- Étape 1 : différences finies
def f(x): return math.exp(math.sin(x))
def f_prime_exacte(x): return math.cos(x) * math.exp(math.sin(x))
x0 = 1.5
exacte = f_prime_exacte(x0)

# Deux erreurs se battent : TRONCATURE (diminue avec h) et ARRONDI (augmente quand h diminue,
# car on soustrait deux nombres presque égaux). Résultat : l'erreur descend puis REMONTE.
avant   = lambda h: (f(x0 + h) - f(x0)) / h                  # ordre 1
centree = lambda h: (f(x0 + h) - f(x0 - h)) / (2 * h)       # ordre 2, meilleure
for k in range(1, 17):
    h = 10.0 ** (-k)
    print(f"h=1e-{k:02d}  avant {abs(avant(h)-exacte)/abs(exacte):.2e}  centrée {abs(centree(h)-exacte)/abs(exacte):.2e}")

eps = np.finfo(float).eps
def meilleur_pas(formule, expos):
    return min((abs(formule(10.0**(-k)) - exacte) / abs(exacte), 10.0**(-k)) for k in expos)
ea, ha = meilleur_pas(avant,   np.arange(6.0, 11.0, 0.05))
ec, hc = meilleur_pas(centree, np.arange(3.0, 9.0, 0.05))
print(f"meilleur h avant   {ha:.1e} (err {ea:.1e}) ; sqrt(eps) = {math.sqrt(eps):.1e}")
print(f"meilleur h centrée {hc:.1e} (err {ec:.1e}) ; eps^(1/3) = {eps**(1/3):.1e}")

# ---------------------------------------------------------------- Étape 2 : nombres duaux
class Dual:
    """Nombre a + b·ε avec ε² = 0.  'valeur' = a, 'derivee' = b.
    Chaque opération propage la valeur ET sa dérivée (règles de dérivation) -> dérivation automatique."""
    def __init__(self, valeur, derivee=0.0):
        self.valeur, self.derivee = valeur, derivee

    @staticmethod
    def _promouvoir(x):
        """Un float ordinaire = une constante, donc dérivée 0."""
        return x if isinstance(x, Dual) else Dual(x)

    def __add__(self, o):                       # (a+bε)+(c+dε) = (a+c) + (b+d)ε
        o = Dual._promouvoir(o)
        return Dual(self.valeur + o.valeur, self.derivee + o.derivee)
    __radd__ = __add__

    def __sub__(self, o):
        o = Dual._promouvoir(o)
        return Dual(self.valeur - o.valeur, self.derivee - o.derivee)
    def __rsub__(self, o): return Dual._promouvoir(o) - self

    def __mul__(self, o):                       # règle du produit : (ad + bc) ε
        o = Dual._promouvoir(o)
        return Dual(self.valeur * o.valeur,
                    self.derivee * o.valeur + self.valeur * o.derivee)
    __rmul__ = __mul__

    def __truediv__(self, o):                   # règle du quotient : (b·c - a·d) / c²
        o = Dual._promouvoir(o)
        return Dual(self.valeur / o.valeur,
                    (self.derivee * o.valeur - self.valeur * o.derivee) / o.valeur ** 2)
    def __rtruediv__(self, o): return Dual._promouvoir(o) / self

    def __pow__(self, n):                       # (u^n)' = n·u^(n-1)·u'
        return Dual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self): return f"{self.valeur} + {self.derivee}·ε"

# Fonctions usuelles : règle de la chaîne -> (sin u)' = cos(u)·u'
def sin(u): return Dual(math.sin(u.valeur), math.cos(u.valeur) * u.derivee)
def exp(u): return Dual(math.exp(u.valeur), math.exp(u.valeur) * u.derivee)

# On évalue en x0 + 1·ε : la partie ε du résultat EST f'(x0). Aucun h, aucune limite.
r = exp(sin(Dual(x0, 1.0)))
print("dual :", r.derivee, "| exacte :", exacte, "| identiques bit à bit :", r.derivee == exacte)

t = sin(Dual(2.0, 1.0)) / Dual(2.0, 1.0)
print("sin(x)/x en 2 :", t.valeur, t.derivee,
      "| analytique :", math.cos(2.0) / 2.0 - math.sin(2.0) / 4.0)

# ---------------------------------------------------------------- Étape 3 : gradient et descente
def gradient(fonction, point):
    """Une dérivée partielle par variable : on met ε=1 sur la variable i, 0 sur les autres."""
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(point.size):
        duaux = [Dual(v, 1.0 if j == i else 0.0) for j, v in enumerate(point)]
        grad[i] = fonction(duaux).derivee
    return grad

def rosenbrock(v):
    """Vallée étroite, minimum en (1,1). N'utilise que + - * ** donc marche sur float ET Dual."""
    x, y = v[0], v[1]
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2

def gradient_a_la_main(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])

p = np.array([-1.2, 1.0])
print("grad auto :", gradient(rosenbrock, p), "| à la main :", gradient_a_la_main(p))

def descente(fonction, depart, pas, iterations):
    """x <- x - eta * grad f(x). 'pas' = eta = taux d'apprentissage."""
    v = np.array(depart, dtype=float); trajet = [v.copy()]
    for _ in range(iterations):
        v = v - pas * gradient(fonction, v)
        trajet.append(v.copy())
    return np.array(trajet)

for pas in [1e-4, 1e-3, 2e-3, 3e-3]:
    fin = descente(rosenbrock, [-1.2, 1.0], pas, 5000)[-1]
    print(f"pas={pas:g} : f = {rosenbrock(fin):.6f}")

# BFGS (scipy) : estime la courbure, choisit lui-même le pas -> 32 itérations vs 5000.
res = minimize(rosenbrock, [-1.2, 1.0], jac=lambda v: gradient(rosenbrock, v), method="BFGS")
print(f"BFGS : {res.nit} itérations, {res.nfev} évaluations, f = {res.fun:.2e}")

# Pas "usuel" 0.01 : explose sur Rosenbrock (silencieusement !), mais OK sur (x²+y²)/2.
with np.errstate(over="ignore", invalid="ignore"):
    v = np.array([-1.2, 1.0])
    for k in range(1, 7):
        v = v - 0.01 * gradient_a_la_main(v)
        print(f"  it {k} : f = {rosenbrock(v):.2e}")

# ---------------------------------------------------------------- Étape 4 : seuil du pas
# f = (x² + c·y²)/2. Chaque itération multiplie la coordonnée par (1 - eta·lambda).
# Convergence <=> |1 - eta·lambda| < 1 pour toutes les valeurs propres <=> eta < 2/L (L = la plus grande).
def descente_quadratique(c, pas, iterations=200, depart=(1.0, 1.0)):
    v = np.array(depart, dtype=float)
    for _ in range(iterations):
        v = v - pas * np.array([v[0], c * v[1]])
    return np.linalg.norm(v)

for c in [1.0, 30.0]:
    L = max(1.0, c)
    print(f"c={c:g}, seuil 2/L = {2/L:.4f}")
    for frac in [0.5, 1.0, 1.9, 2.0, 2.05]:
        print(f"  eta={frac}/L : ||x|| = {descente_quadratique(c, frac/L):.3e}")
# 1.0/L : facteur 0 -> convergence en 1 pas ; 2.0/L : facteur -1 -> saute sans converger ; >2/L : diverge.

# Conditionnement kappa = L/mu : la direction "molle" (facteur 1 - eta/kappa) ralentit tout.
for c in [1.0, 10.0, 19.0, 30.0, 100.0]:
    print(f"kappa={c:4.0f} : ||x|| = {descente_quadratique(c, 1.9/max(1.0, c)):.3e}")

# ---------------------------------------------------------------- Étape 5 : bifurcations
# f(x) = x²/2 - x³/3  =>  x <- (1-eta)·x + eta·x²   (itération, pas une vraie "descente" quadratique)
def iterer(eta, depart=0.37, transitoire=20000, garder=200):
    """Laisse passer le transitoire, puis renvoie les valeurs visitées (None si divergence)."""
    x = depart
    for _ in range(transitoire):
        x = (1 - eta) * x + eta * x * x
        if not np.isfinite(x) or abs(x) > 1e8:
            return None
    vis = []
    for _ in range(garder):
        x = (1 - eta) * x + eta * x * x
        vis.append(x)
    return np.array(vis)

for eta in [1.9, 2.01, 2.1, 2.44, 2.45, 2.55, 2.57, 2.8, 3.0, 3.0001]:
    v = iterer(eta)
    print(f"eta={eta:6.4f} : " + ("diverge" if v is None else f"{len(np.unique(np.round(v, 8)))} valeur(s) distincte(s)"))
# 1 = point fixe, 2 = cycle de 2, 4 = cycle de 4, ... 200 = chaos. Doublements de période !

# Diagramme de bifurcation : pour chaque eta (vectorisé), on itère, jette le transitoire, trace la suite.
etas = np.linspace(1.5, 3.0, 600)
x = np.full(etas.shape, 0.37)
for _ in range(1500):
    x = np.where(np.abs(x) > 1e3, np.nan, (1 - etas) * x + etas * x * x)
X, Y = [], []
for _ in range(80):
    x = np.where(np.abs(x) > 1e3, np.nan, (1 - etas) * x + etas * x * x)
    X.append(etas.copy()); Y.append(x.copy())
plt.figure(figsize=(9, 5)); plt.plot(np.concatenate(X), np.concatenate(Y), ",k", alpha=0.5)
plt.xlabel("pas η"); plt.ylabel("valeurs visitées"); plt.title("Diagramme de bifurcation de la descente de gradient")
plt.savefig(FIG + "tp3_bifurcation.png", dpi=120); plt.close()

# Lien avec la suite logistique u <- r·u(1-u), via x = A·u + 1, A = -(eta+1)/eta, r = eta+1.
for eta in [1.5, 2.3, 2.8]:
    r_, A_ = eta + 1, -(eta + 1) / eta
    u, x = 0.37, A_ * 0.37 + 1.0
    ecart = 0.0
    for _ in range(50):
        u = r_ * u * (1 - u)
        x = (1 - eta) * x + eta * x * x
        ecart = max(ecart, abs(x - (A_ * u + 1.0)))
    print(f"eta={eta} : écart max entre les deux suites {ecart:.2e}")   # grand en 2.8 = chaos

# Piège de l'énoncé : un départ malheureux se déguise en résultat.
# En eta = 2.5 le vrai attracteur est un cycle de 4, mais depart = 0.4 tombe pile sur un
# cycle de 2 INSTABLE dont les arrondis ne le font jamais sortir.
for d in [0.37, 0.4]:
    print(f"eta=2.5, départ {d} : {len(np.unique(np.round(iterer(2.5, depart=d), 8)))} valeur(s)")
