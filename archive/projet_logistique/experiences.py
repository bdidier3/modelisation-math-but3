"""Toutes les expériences du projet, dans le même ordre que le README.
Lancer : python3 experiences.py

Chaque partie pose une question, fait la mesure, et affiche ce qu'il faut regarder.
Les figures sont écrites dans figures/.
"""
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer        # uniquement pour CHARGER les données
from sklearn.linear_model import LogisticRegression     # uniquement comme référence en section 7

from autodiff import gradient, softplus_compose
from modele import (Logistique, puissance_iteree, plus_petite_valeur_propre,
                    descente, newton)

# Chemin absolu : le script marche quel que soit le dossier d'où on le lance.
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "")
os.makedirs(FIG, exist_ok=True)
# Sous Windows, la console n'est pas toujours en UTF-8 : sans ça, afficher π ou λ plante.
sys.stdout.reconfigure(encoding="utf-8")
LAMBDA = 1e-2                 # régularisation L2 : garantit un minimum unique (voir README)
rng = np.random.default_rng(0)


def titre(texte):
    print("\n" + "=" * 78 + "\n" + texte + "\n" + "=" * 78)


# =============================================================== 0. Données
donnees = load_breast_cancer()
X_brut, y01 = donnees.data, donnees.target
y = 2.0 * y01 - 1.0                                     # {0,1} -> {-1,+1}
ordre = rng.permutation(len(y))
coupe = int(0.8 * len(y))
app, test = ordre[:coupe], ordre[coupe:]                # 80 % apprentissage, 20 % test


def avec_biais(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


# La normalisation utilise UNIQUEMENT les statistiques de l'apprentissage (pas de fuite).
moy, ecart = X_brut[app].mean(axis=0), X_brut[app].std(axis=0)
X_std = (X_brut - moy) / ecart
brut = Logistique(avec_biais(X_brut[app]), y[app], LAMBDA)
std = Logistique(avec_biais(X_std[app]), y[app], LAMBDA)
X_test_std, y_test = avec_biais(X_std[test]), y[test]


def precision(w, X, y):
    return np.mean(np.sign(X @ w) == y)


def sigma_max_par_puissance(X):
    """σ_max(X) = racine de la plus grande valeur propre de XᵀX (appliquée sans la former)."""
    valeur, k = puissance_iteree(lambda v: X.T @ (X @ v), X.shape[1])
    return np.sqrt(valeur), k


# =============================================================== 1. Les duaux sont-ils justes ?
def section_1():
    titre("1. Gradient par nombres duaux vs gradient à la main vs différences finies")
    w = rng.normal(size=std.p)
    g_dual = gradient(std.perte, w)
    g_main = std.gradient_analytique(w)
    h = 6e-6                                            # meilleur pas centré trouvé au TP3
    g_df = np.array([(std.perte(w + h * e) - std.perte(w - h * e)) / (2 * h)
                     for e in np.eye(std.p)])
    norme = np.linalg.norm(g_main)
    print(f"écart relatif duaux / à la main       : {np.linalg.norm(g_dual - g_main) / norme:.2e}")
    print(f"écart relatif diff. finies / à la main : {np.linalg.norm(g_df - g_main) / norme:.2e}")
    print(f"composantes identiques bit à bit (duaux = main) : {np.sum(g_dual == g_main)} / {std.p}")
    # Test de robustesse : un point où la forme naïve log(1+e^t) déborderait.
    w_extreme = 50 * np.ones(std.p)
    g = gradient(std.perte, w_extreme)
    # Le piège des coins : en w = 0, toutes les marges valent exactement 0.
    piege = Logistique(std.X, std.y, LAMBDA, softplus=softplus_compose)
    w0 = np.zeros(std.p)
    print(f"en w = 0, softplus composé   : ‖∇ duaux - ∇ main‖ = "
          f"{np.linalg.norm(gradient(piege.perte, w0) - std.gradient_analytique(w0)):.3e}  <- FAUX")
    print(f"en w = 0, softplus primitive : ‖∇ duaux - ∇ main‖ = "
          f"{np.linalg.norm(gradient(std.perte, w0) - std.gradient_analytique(w0)):.3e}")
    print(f"           (‖∇ main‖ en 0 = {np.linalg.norm(std.gradient_analytique(w0)):.3f} ; "
          f"‖∇ composé‖ en 0 = {np.linalg.norm(gradient(piege.perte, w0)):.3f})")
    res = minimize(piege.perte, w0, jac=lambda w: gradient(piege.perte, w), method="BFGS")
    print(f"BFGS avec le gradient piégé : « {res.message} » après {res.nit} itération(s), "
          f"f = {res.fun:.4f} (optimum ≈ 0.093)")
    print(f"au point extrême w=50 : gradient fini ? {np.all(np.isfinite(g))}, "
          f"écart au témoin {np.linalg.norm(g - std.gradient_analytique(w_extreme)) / np.linalg.norm(g):.1e}")


# =============================================================== 2. Ce que coûtent les duaux
def section_2():
    titre("2. Coût du gradient : mode direct (p passes) vs formule à la main (1 passe)")
    print("   p | duaux (ms) | main (ms) | rapport")
    tailles, rapports = [10, 31, 100, 300], []
    for p in tailles:
        X = avec_biais(rng.normal(size=(coupe, p - 1)))
        m = Logistique(X, y[app], LAMBDA)
        w = rng.normal(size=p) * 0.1
        t0 = time.perf_counter(); gradient(m.perte, w); t_dual = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(50):
            m.gradient_analytique(w)
        t_main = (time.perf_counter() - t0) / 50
        rapports.append(t_dual / t_main)
        print(f"{p:4d} | {t_dual * 1e3:10.2f} | {t_main * 1e3:9.4f} | {t_dual / t_main:7.0f}")
    pente = np.polyfit(np.log(tailles), np.log(rapports), 1)[0]
    print(f"pente log-log du rapport en fonction de p : {pente:.2f}  (1 = coût linéaire en p)")


# =============================================================== 3. Conditionnement
def section_3():
    titre("3. Conditionnement : données brutes vs normalisées")
    resultats = {}
    for nom, m in [("brutes", brut), ("normalisées", std)]:
        s_puiss, k = sigma_max_par_puissance(m.X)
        s = np.linalg.svd(m.X, compute_uv=False)
        L = m.constante_L_globale(s_puiss)
        print(f"{nom:12s}: σ_max puissance {s_puiss:.6e} ({k} it.) | svd {s[0]:.6e} "
              f"| écart rel. {abs(s_puiss - s[0]) / s[0]:.1e}")
        print(f"{'':12s}  κ(X) = {s[0] / s[-1]:.3e}   L_globale = {L:.3e}   2/L = {2 / L:.3e}")
        resultats[nom] = (s, L)

    # Le spectre complet, pour voir d'où vient le mauvais conditionnement.
    plt.figure(figsize=(7, 4))
    for nom, (s, _) in resultats.items():
        plt.semilogy(s / s[0], "o-", ms=3, label=nom)
    plt.xlabel("indice"); plt.ylabel("σ_i / σ_1"); plt.legend()
    plt.title("Spectre de la matrice de données (normalisé par σ₁)")
    plt.tight_layout(); plt.savefig(FIG + "spectre_donnees.png", dpi=120); plt.close()
    return resultats


# =============================================================== 4. Optimum de référence et courbure locale
def section_4():
    titre("4. Optimum w* (Newton) et courbure à l'optimum")
    w_etoile = newton(std, np.zeros(std.p))
    f_etoile = std.perte(w_etoile)
    print(f"f(w*) = {f_etoile:.12f}  | ‖∇f(w*)‖ = {np.linalg.norm(std.gradient_analytique(w_etoile)):.1e}")
    H = std.hessienne(w_etoile)
    lam_max, k1 = puissance_iteree(lambda v: H @ v, std.p)
    lam_min, k2 = plus_petite_valeur_propre(H, lam_max, iterations=20000)
    ref = np.linalg.eigvalsh(H)
    print(f"λmax(H*) puissance {lam_max:.6e} ({k1} it.) | eigvalsh {ref[-1]:.6e}")
    print(f"λmin(H*) puissance décalée {lam_min:.6e} ({k2} it.) | eigvalsh {ref[0]:.6e}")
    print(f"κ(H*) = {ref[-1] / ref[0]:.1f}")
    print(f"précision test : {precision(w_etoile, X_test_std, y_test):.4f}")
    return w_etoile, f_etoile, ref


# =============================================================== 5. Seuil de pas
def regime(pas, f_etoile, iterations=4000, garder=200):
    """Classe une descente : 'converge', 'oscille' (bornée sans converger) ou 'diverge'."""
    w, hist = descente(std.gradient_analytique, np.zeros(std.p), pas, iterations, std.perte)
    if len(hist) < iterations or not np.isfinite(hist[-1]) or hist[-1] > 1e6:
        return "diverge", hist
    if hist[-1] - f_etoile < 1e-9:
        return "converge", hist
    return "oscille", hist


def section_5(L_globale, valeurs_propres, f_etoile):
    titre("5. Où la descente cesse-t-elle de converger ?")
    seuil_global = 2 / L_globale
    seuil_local = 2 / valeurs_propres[-1]
    seuil_reg = 2 / LAMBDA
    print(f"2/L_globale (garanti partout)       = {seuil_global:.4f}")
    print(f"2/λmax(H*)  (stabilité locale en w*) = {seuil_local:.4f}   "
          f"soit {seuil_local / seuil_global:.2f} × 2/L_globale")
    print(f"2/λ         (au-delà, la pénalité seule explose) = {seuil_reg:.1f}")

    # Recherche du seuil réel par dichotomie sur le régime observé.
    bas, haut = seuil_global, 3 * seuil_local
    for _ in range(30):
        milieu = (bas + haut) / 2
        if regime(milieu, f_etoile)[0] == "converge":
            bas = milieu
        else:
            haut = milieu
    print(f"seuil MESURÉ (dichotomie)            = {bas:.4f}   écart à 2/λmax(H*) : "
          f"{abs(bas - seuil_local) / seuil_local:.1e}")

    print("\n pas / (2/λmax(H*)) |  régime   | dernières pertes")
    for frac in [0.5, 0.99, 1.01, 1.2, 1.5, 2.0, 3.0, 6.0, 23.0, 23.3]:
        nom, hist = regime(frac * seuil_local, f_etoile)
        fin = np.unique(np.round(hist[-200:], 9)) if len(hist) else []
        print(f"{frac:19.2f} | {nom:9s} | {len(fin)} valeur(s) distincte(s), "
              f"max f - f* = {(hist[-200:].max() - f_etoile) if len(hist) else np.nan:.2e}")
    return seuil_local


def section_5_bifurcation(seuil_local, w_etoile):
    """Diagramme de bifurcation : on projette w sur le vecteur propre dominant de H*."""
    H = std.hessienne(w_etoile)
    _, vecteurs = np.linalg.eigh(H)
    u = vecteurs[:, -1]                                 # direction la plus raide
    fracs = np.linspace(0.8, 8.0, 400)
    X_pts, Y_pts = [], []
    for frac in fracs:
        w, _ = descente(std.gradient_analytique, np.zeros(std.p), frac * seuil_local, 3000)
        pas = frac * seuil_local
        for _ in range(60):
            w = w - pas * std.gradient_analytique(w)
            X_pts.append(frac)
            Y_pts.append((w - w_etoile) @ u)
    plt.figure(figsize=(9, 5))
    plt.plot(X_pts, Y_pts, ",k", alpha=0.6)
    plt.axvline(1.0, color="tab:red", lw=0.8, label="η = 2/λmax(H*)")
    plt.xlabel("pas η / (2/λmax(H*))")
    plt.ylabel("(w - w*) · u₁  en régime établi")
    plt.title("Régression logistique : bifurcations de la descente de gradient")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG + "bifurcation_logistique.png", dpi=130); plt.close()


# =============================================================== 6. Vitesse vs conditionnement
def iterations_pour(modele, pas, f_etoile, tol=1e-8, maxi=200000):
    """Nombre d'itérations pour atteindre f - f* < tol (ou maxi si jamais atteint)."""
    w = np.zeros(modele.p)
    for k in range(1, maxi + 1):
        w = w - pas * modele.gradient_analytique(w)
        if k % 10 == 0 and modele.perte(w) - f_etoile < tol:
            return k
    return maxi


def section_6(L_std, f_etoile):
    titre("6. Combien coûte le mauvais conditionnement ?")
    # Brutes : on prend aussi le meilleur pas garanti, 1/L.
    s_brut, _ = sigma_max_par_puissance(brut.X)
    L_brut = brut.constante_L_globale(s_brut)
    w_ref_brut = minimize(brut.perte, np.zeros(brut.p), jac=brut.gradient_analytique,
                          method="L-BFGS-B", options={"maxiter": 20000, "gtol": 1e-12}).x
    w_ref_brut = newton(brut, w_ref_brut, iterations=10)
    f_brut = brut.perte(w_ref_brut)
    _, hist_brut = descente(brut.gradient_analytique, np.zeros(brut.p), 1 / L_brut, 20000, brut.perte)
    _, hist_std = descente(std.gradient_analytique, np.zeros(std.p), 1 / L_std, 20000, std.perte)

    # Blanchiment par SVD : on remplace X par U√n (colonnes orthonormées à √n près), κ(X) = 1.
    U, s, Vt = np.linalg.svd(std.X[:, :-1] - std.X[:, :-1].mean(axis=0), full_matrices=False)
    blanc = Logistique(avec_biais(U * np.sqrt(std.n)), std.y, LAMBDA)
    w_blanc = newton(blanc, np.zeros(blanc.p))
    L_blanc = blanc.constante_L_globale(sigma_max_par_puissance(blanc.X)[0])
    _, hist_blanc = descente(blanc.gradient_analytique, np.zeros(blanc.p), 1 / L_blanc, 20000, blanc.perte)

    for nom, hist, f_min in [("brutes", hist_brut, f_brut), ("normalisées", hist_std, f_etoile),
                             ("blanchies", hist_blanc, blanc.perte(w_blanc))]:
        ecarts = hist - f_min
        atteint = np.argmax(ecarts < 1e-8) + 1 if np.any(ecarts < 1e-8) else None
        print(f"{nom:12s}: f - f* après 20 000 it. = {ecarts[-1]:.2e} | "
              f"f - f* < 1e-8 atteint à l'itération {atteint}")
    print(f"ATTENTION : blanchir change la pénalité (λ‖w‖² ne porte plus sur les mêmes coefficients), "
          f"donc f* diffère ({blanc.perte(w_blanc):.4f} vs {f_etoile:.4f}) : ce n'est pas le même problème.")
    Ub = (X_test_std[:, :-1] - std.X[:, :-1].mean(axis=0)) @ Vt.T / s
    print(f"précision test du modèle blanchi : {precision(w_blanc, avec_biais(Ub * np.sqrt(std.n)), y_test):.4f}")

    plt.figure(figsize=(8, 4.5))
    for nom, hist, f_min in [("brutes", hist_brut, f_brut), ("normalisées", hist_std, f_etoile),
                             ("blanchies (SVD)", hist_blanc, blanc.perte(w_blanc))]:
        plt.semilogy(np.maximum(hist - f_min, 1e-16), label=nom)
    plt.xlabel("itération"); plt.ylabel("f(w_k) - f*"); plt.xscale("log")
    plt.title("Descente à pas 1/L : le conditionnement décide de tout"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG + "convergence_conditionnement.png", dpi=120); plt.close()


# =============================================================== 7. SVD tronquée des variables
def section_7():
    titre("7. Combien de directions SVD faut-il garder ?")
    Xc = std.X[:, :-1]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    energie = np.cumsum(s ** 2) / np.sum(s ** 2)
    print(" k | énergie | κ(X_k)  | iter. pas 1/L | précision test")
    precisions = []
    for k in [1, 2, 3, 5, 7, 10, 15, 20, 30]:
        Z_app = avec_biais(Xc @ Vt[:k].T)               # projection sur k directions principales
        Z_test = avec_biais(X_test_std[:, :-1] @ Vt[:k].T)
        m = Logistique(Z_app, std.y, LAMBDA)
        w_k = newton(m, np.zeros(m.p))
        sv = np.linalg.svd(Z_app, compute_uv=False)
        L = m.constante_L_globale(sv[0])
        it = iterations_pour(m, 1 / L, m.perte(w_k), maxi=50000)
        acc = precision(w_k, Z_test, y_test)
        precisions.append((k, energie[k - 1], acc))
        print(f"{k:2d} | {energie[k - 1]:.4f}  | {sv[0] / sv[-1]:7.1f} | {it:13d} | {acc:.4f}")
    k95 = int(np.argmax(energie >= 0.95)) + 1
    print(f"95 % de l'énergie dès k = {k95}")

    ks, en, ac = zip(*precisions)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, ac, "o-", label="précision test")
    ax.plot(ks, en, "s--", label="énergie conservée")
    ax.set_xlabel("k directions gardées"); ax.legend(); ax.set_ylim(0.4, 1.01)
    ax.set_title("SVD tronquée des variables : énergie vs utilité")
    plt.tight_layout(); plt.savefig(FIG + "svd_tronquee.png", dpi=120); plt.close()


# =============================================================== 8. Références
def section_8(w_etoile, L_std, f_etoile):
    titre("8. Confrontation aux références (scipy, scikit-learn)")
    res = minimize(std.perte, np.zeros(std.p), jac=lambda w: gradient(std.perte, w), method="BFGS")
    print(f"BFGS (scipy, gradient par MES duaux) : « {res.message} » {res.nit} it., {res.nfev} évaluations, "
          f"‖w - w*‖ = {np.linalg.norm(res.x - w_etoile):.1e}")
    it_desc = iterations_pour(std, 1 / L_std, f_etoile)
    print(f"descente pas 1/L (garanti)           : {it_desc} it. pour f - f* < 1e-8")
    # scikit-learn minimise ½‖w‖² + C Σ log-perte : identique à notre f à un facteur près si C = 1/(nλ).
    sk = LogisticRegression(C=1 / (std.n * LAMBDA), tol=1e-12, max_iter=10000)
    sk.fit(std.X[:, :-1], y01[app])
    w_sk = np.append(sk.coef_.ravel(), sk.intercept_)
    print(f"scikit-learn : ‖w_sk - w*‖ / ‖w*‖ = {np.linalg.norm(w_sk - w_etoile) / np.linalg.norm(w_etoile):.1e}, "
          f"précision test {precision(w_sk, X_test_std, y_test):.4f}")


if __name__ == "__main__":
    section_1()
    section_2()
    spectres = section_3()
    L_std = spectres["normalisées"][1]
    w_etoile, f_etoile, vp = section_4()
    seuil_local = section_5(L_std, vp, f_etoile)
    section_5_bifurcation(seuil_local, w_etoile)
    section_6(L_std, f_etoile)
    section_7()
    section_8(w_etoile, L_std, f_etoile)
