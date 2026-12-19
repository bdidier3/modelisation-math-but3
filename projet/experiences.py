"""ParkRank : toutes les expériences, dans le même ordre que le README.
Lancer : python3 experiences.py   (les figures vont dans figures/)

Chaque partie pose une question, fait la mesure, et affiche ce qu'il faut regarder.
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse as sp
from matplotlib.collections import LineCollection
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.stats import kendalltau, spearmanr

from arbres import graphe_aleatoire_plan, kruskal, prim
from donnees import (ENTREE_HOTELS, ENTREE_PRINCIPALE, PART_HOTELS, charger_attractions, charger_debits,
                     charger_reseau, distances_a_pied, en_metres)
from markov import (distance_variation_totale, loi_stationnaire, modele_gravite,
                    normaliser_lignes, pagerank, pagerank_systeme)

# Chemin absolu : le script marche quel que soit le dossier d'où on le lance.
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "")
os.makedirs(FIG, exist_ok=True)
# Sous Windows, la console n'est pas toujours en UTF-8 : sans ça, afficher π ou λ plante.
sys.stdout.reconfigure(encoding="utf-8")
COULEURS = {"sensations": "tab:red", "famille": "tab:blue", "enfants": "tab:green", "calme": "tab:gray"}

# Attractivité de chaque catégorie pour un visiteur « moyen ». Valeurs choisies par moi
# (rien ne les démontre) : la partie 2 regarde ce qui change si on s'en passe.
ATTRACTIVITE = {"sensations": 4.0, "famille": 2.0, "enfants": 1.0, "calme": 1.0}
PORTEE = 150.0          # en mètres : à 150 m de plus, une attraction est e ≈ 2,7 fois moins tentante
AMORTISSEMENT = 0.85


def titre(texte):
    print("\n" + "=" * 78 + "\n" + texte + "\n" + "=" * 78)


def rho_p(x, y):
    """ρ de Spearman et sa p-value, écrits ensemble : avec 38 attractions, un ρ seul ne suffit pas."""
    rho, p = spearmanr(x, y)
    return f"ρ = {rho:+.3f} (p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})"


def depart_entrees(part_hotels=PART_HOTELS, sur_reseau=False):
    """Où entrent les visiteurs : une loi de probabilité sur les attractions (ou sur les points de chemin).

    (1 - part_hotels) entrent par l'entrée principale, part_hotels par l'entrée des hôtels
    (seulement les clients des hôtels du parc). part_hotels = 0 redonne l'ancien modèle à une entrée.
    """
    principale, hotels = (noeud_entree, noeud_hotels) if sur_reseau else (attr_entree, attr_hotels)
    v = np.zeros(reseau.n if sur_reseau else n_attr)
    v[principale] += 1 - part_hotels
    v[hotels] += part_hotels
    return v


def court(nom):
    return nom.split(" - ")[0].split(" powered")[0].replace("Journey through Morrowland", "").strip()


# =============================================================== 0. Les données
# (chargées dans le bloc __main__ en bas du fichier, pour qu'importer ce module ne lance rien)
def partie_0():
    titre("0. Les données")
    print(f"réseau de chemins : {reseau.n} points, {len(reseau.aretes)} bouts de chemin, "
          f"{reseau.longueurs.sum() / 1000:.1f} km ({nb_morceaux} morceaux séparés, je garde le plus grand)")
    print(f"attractions reliées : {n_attr}, manquantes : {manquantes}")
    print(f"écart max entre une attraction et son point de chemin : "
          f"{max(a.ecart_accroche for a in attractions):.0f} m")
    print(f"distance à pied entre deux attractions : moyenne {D[np.triu_indices(n_attr, 1)].mean():.0f} m, "
          f"max {D.max():.0f} m")
    print(f"attraction la plus proche de l'entrée principale : {noms[attr_entree]} "
          f"(à {np.linalg.norm(attractions[attr_entree].xy - pos_principale):.0f} m à vol d'oiseau, "
          f"point de chemin à {np.linalg.norm(reseau.xy[noeud_entree] - pos_principale):.0f} m)")
    print(f"attraction la plus proche de l'entrée des hôtels (quartier espagnol) : {noms[attr_hotels]} "
          f"| {D[attr_entree, attr_hotels]:.0f} m à pied entre les deux | "
          f"part des visiteurs par l'entrée des hôtels (hypothèse) : {PART_HOTELS:.0%}")


# =============================================================== 1. Le plan tout seul
def masse_autour(pi_reseau, rayon=50.0):
    """Probabilité totale des points de chemin à moins de `rayon` mètres de chaque attraction."""
    return np.array([pi_reseau[np.linalg.norm(reseau.xy - a.xy, axis=1) < rayon].sum()
                     for a in attractions])


def partie_1():
    titre("1. Le plan tout seul : un visiteur qui marche au hasard sur les chemins")
    A = reseau.matrice_adjacence(poids=False)
    P = normaliser_lignes(A)
    degre = np.asarray(A.sum(axis=1)).ravel()
    print("lignes stochastiques :", np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1))
    print("graphe biparti ?", nx.is_bipartite(nx.Graph(reseau.aretes.tolist())))

    t0 = time.perf_counter()
    pi, k = loi_stationnaire(P, tol=1e-12)
    print(f"loi stationnaire par puissance itérée (marche paresseuse) : {k} itérations, "
          f"{time.perf_counter() - t0:.1f} s")
    theorie = degre / degre.sum()                       # π_i = degré_i / 2m
    print(f"écart max avec la formule π = degré / 2m : {np.abs(pi - theorie).max():.1e} "
          f"(valeurs de π autour de {theorie.mean():.1e})")

    pr, k = pagerank(P, AMORTISSEMENT)
    ref = nx.pagerank(nx.Graph(reseau.aretes.tolist()), alpha=AMORTISSEMENT, tol=1e-12, max_iter=1000, weight=None)
    ref = np.array([ref[i] for i in range(reseau.n)])
    print(f"mon PageRank (d = {AMORTISSEMENT}) : {k} itérations | écart avec networkx {np.abs(pr - ref).max():.1e}")
    print(f"corrélation PageRank / degré : {spearmanr(pr, degre)[0]:.3f}")

    for nom, valeurs in [("loi stationnaire", pi), ("PageRank", pr)]:
        masse = masse_autour(valeurs)
        rho, p = spearmanr(masse, attente)
        print(f"{nom:17s} autour des attractions vs attente réelle : Spearman ρ = {rho:+.2f} (p = {p:.2f})")

    fig, ax = plt.subplots(figsize=(7, 8))
    ax.add_collection(LineCollection(reseau.xy[reseau.aretes], colors="0.8", lw=0.6))
    sc = ax.scatter(*reseau.xy.T, c=degre, s=4, cmap="viridis")
    ax.plot(*reseau.contour.T, "g-", lw=0.8)
    for a in attractions:
        ax.plot(*a.xy, "r^", ms=5)
    plt.colorbar(sc, label="degré du point = π × 2m")
    ax.set_aspect("equal"); ax.set_xlim(-200, 420); ax.set_ylim(-470, 470); ax.axis("off")
    ax.set_title("Marche au hasard sur le plan : π ne dépend que du degré")
    plt.tight_layout(); plt.savefig(FIG + "1_plan_seul.png", dpi=120); plt.close()


# =============================================================== 2. Modèle de gravité
def partie_2():
    titre("2. Modèle de gravité : on choisit plutôt une attraction attirante ET proche")
    P = modele_gravite(D, attractivite, PORTEE)
    pi, k = pagerank(P, AMORTISSEMENT)
    G = nx.DiGraph()
    for i in range(n_attr):
        for j in range(n_attr):
            if P[i, j] > 0:
                G.add_edge(i, j, weight=P[i, j])
    ref = nx.pagerank(G, alpha=AMORTISSEMENT, tol=1e-12, max_iter=1000)
    print(f"mon PageRank : {k} itérations | écart avec networkx {max(abs(ref[i] - pi[i]) for i in range(n_attr)):.1e}")

    print(f"\nSpearman avec l'attente réelle ({n_attr} attractions) :")
    print(f"  catégorie seule (sans plan)          : {rho_p(attractivite, attente)}")
    print("   portée (m) | plan seul (attractivité = 1) | plan + catégorie | dans « sensations » seulement")
    sens = np.array([c == "sensations" for c in categories])
    lignes = []
    for portee in [50, 100, 150, 250, 400, 800, np.inf]:
        pi_geo, _ = pagerank(modele_gravite(D, np.ones(n_attr), portee), AMORTISSEMENT)
        pi_tout, _ = pagerank(modele_gravite(D, attractivite, portee), AMORTISSEMENT)
        r_geo = spearmanr(pi_geo, attente)[0] if np.ptp(pi_geo) > 1e-12 else np.nan
        r_tout = spearmanr(pi_tout, attente)[0]
        # À portée infinie, toutes les « sensations » ont le même π : corrélation non définie.
        r_sens = spearmanr(pi_tout[sens], attente[sens])[0] if np.ptp(pi_tout[sens]) > 1e-12 else np.nan
        lignes.append((portee, r_geo, r_tout, r_sens))
        print(f"   {portee:>9} | {r_geo:+28.3f} | {r_tout:+16.3f} | {r_sens:+.3f}")
    pi_geo, _ = pagerank(modele_gravite(D, np.ones(n_attr), PORTEE), AMORTISSEMENT)
    print(f"  à portée {PORTEE:.0f} m : plan seul {rho_p(pi_geo, attente)} | plan + catégorie {rho_p(pi, attente)} "
          f"| « sensations » seules ({sens.sum()}) {rho_p(pi[sens], attente[sens])}")

    print("\nclassement (portée 150 m) :   rang PageRank | rang attente réelle")
    ordre_pi = np.argsort(-pi)
    rang_attente = np.argsort(np.argsort(-attente)) + 1
    for r, i in enumerate(ordre_pi[:10], 1):
        print(f"  {r:2d}. {noms[i]:28s} π = {pi[i]:.4f} | attente {attente[i]:4.0f} min (rang {rang_attente[i]})")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for c, coul in COULEURS.items():
        m = np.array([x == c for x in categories])
        ax.scatter(pi[m], attente[m], c=coul, label=c, s=30)
    for i in range(n_attr):
        if attente[i] >= 14 or pi[i] > 0.04:
            ax.annotate(noms[i], (pi[i], attente[i]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("PageRank π (modèle de gravité, portée 150 m)"); ax.set_ylabel("attente moyenne réelle (min)")
    ax.set_title(f"PageRank vs attente réelle : ρ de Spearman = {spearmanr(pi, attente)[0]:.2f}")
    ax.legend(); plt.tight_layout(); plt.savefig(FIG + "2_pagerank_vs_attente.png", dpi=120); plt.close()

    portees, r_geo, r_tout, r_sens = zip(*lignes)
    x = [p if np.isfinite(p) else 1600 for p in portees]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(x, r_geo, "o-", label="plan seul")
    ax.semilogx(x, r_tout, "s-", label="plan + catégorie")
    ax.semilogx(x, r_sens, "^-", label="plan + catégorie, « sensations » seules")
    ax.axhline(spearmanr(attractivite, attente)[0], color="k", ls="--", label="catégorie seule")
    ax.set_xticks(x); ax.set_xticklabels([str(int(p)) if np.isfinite(p) else "∞" for p in portees])
    ax.set_xlabel("portée (m)"); ax.set_ylabel("ρ de Spearman avec l'attente"); ax.legend(fontsize=8)
    ax.set_title("Qu'apporte le plan en plus de la catégorie ?")
    plt.tight_layout(); plt.savefig(FIG + "2_portee.png", dpi=120); plt.close()
    return P, pi


# =============================================================== 3. Profils de visiteurs
PROFILS = {
    "famille": {"sensations": 0.5, "famille": 3.0, "enfants": 3.0, "calme": 2.0},
    "sensations": {"sensations": 6.0, "famille": 1.0, "enfants": 0.1, "calme": 0.5},
    "moyen": ATTRACTIVITE,
}


def partie_3():
    titre("3. Personnalisation : famille, amateurs de sensations, visiteur moyen")
    resultats = {}
    for profil, poids in PROFILS.items():
        a = np.array([poids[c] for c in categories])
        pi, _ = pagerank(modele_gravite(D, a, PORTEE), AMORTISSEMENT, perso=a)
        resultats[profil] = pi
        top = np.argsort(-pi)[:6]
        print(f"{profil:11s}: " + ", ".join(noms[i] for i in top))
    print()
    for p1, p2 in [("famille", "sensations"), ("famille", "moyen"), ("sensations", "moyen")]:
        tau = kendalltau(resultats[p1], resultats[p2])[0]
        commun = len(set(np.argsort(-resultats[p1])[:10]) & set(np.argsort(-resultats[p2])[:10]))
        print(f"{p1:10s} vs {p2:10s}: τ de Kendall = {tau:+.2f}, top 10 en commun = {commun}/10")
    for profil, pi in resultats.items():
        print(f"{profil:11s}: Spearman avec l'attente réelle {rho_p(pi, attente)}")

    # Effet des entrées : même attractivité pour tout le monde, mais les visiteurs (ré)apparaissent
    # aux entrées au lieu de n'importe où. Deux entrées : la principale (presque tout le monde) et
    # celle des hôtels, dans le quartier espagnol (seulement les clients des hôtels du parc).
    P_moyen = modele_gravite(D, attractivite, PORTEE)
    pi_unif, _ = pagerank(P_moyen, AMORTISSEMENT)
    proche_p = np.argsort(D[attr_entree])[:5]
    proche_h = np.argsort(D[attr_hotels])[:5]
    print(f"\n5 attractions les plus proches de l'entrée principale : {', '.join(noms[i] for i in proche_p)}")
    print(f"5 attractions les plus proches de l'entrée des hôtels  : {', '.join(noms[i] for i in proche_h)}")
    print("   part par l'entrée des hôtels | masse près de l'entrée principale | près de l'entrée des hôtels "
          "| Spearman avec l'attente")
    print(f"   {'(sans entrée, uniforme)':>28s} | {pi_unif[proche_p].sum():33.3f} | {pi_unif[proche_h].sum():27.3f} "
          f"| {rho_p(pi_unif, attente)}")
    parts = [0.0, 0.05, 0.10, 0.20, 0.30]
    masses_p, masses_h = [], []
    for h in parts:
        pi_h, _ = pagerank(P_moyen, AMORTISSEMENT, perso=depart_entrees(h))
        masses_p.append(pi_h[proche_p].sum()); masses_h.append(pi_h[proche_h].sum())
        print(f"   {h:28.0%} | {masses_p[-1]:33.3f} | {masses_h[-1]:27.3f} | {rho_p(pi_h, attente)}")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = 100 * np.array(parts)
    ax.plot(x, masses_p, "o-", color="tab:blue", label="5 attractions près de l'entrée principale")
    ax.plot(x, masses_h, "s-", color="tab:orange", label="5 attractions près de l'entrée des hôtels")
    ax.axhline(pi_unif[proche_p].sum(), color="tab:blue", ls=":", label="sans entrée (uniforme)")
    ax.axhline(pi_unif[proche_h].sum(), color="tab:orange", ls=":")
    ax.axvline(100 * PART_HOTELS, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("part des visiteurs qui entrent par l'entrée des hôtels (%)")
    ax.set_ylabel("part de la masse de PageRank"); ax.legend(fontsize=8)
    ax.set_title("Deux entrées : qui profite des clients des hôtels ?")
    plt.tight_layout(); plt.savefig(FIG + "3_entrees.png", dpi=120); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True)
    for ax, (profil, pi) in zip(axes, resultats.items()):
        top = np.argsort(-pi)[:10][::-1]
        ax.barh([noms[i] for i in top], pi[top], color=[COULEURS[categories[i]] for i in top])
        ax.set_title(f"profil « {profil} »"); ax.tick_params(axis="y", labelsize=8)
    axes[1].set_xlabel("PageRank personnalisé = part des passages du visiteur\n"
                       "(ce n'est PAS un niveau de sensations : toutes les rouges ont le même poids)")
    plt.tight_layout(); plt.savefig(FIG + "3_profils.png", dpi=120); plt.close()


# =============================================================== 4. Panne et sortie du parc
def partie_4(P, pi):
    titre("4. Une attraction tombe en panne, et combien d'attractions fait un visiteur")
    panne = int(np.argmax(attente))
    a = attractivite.copy(); a[panne] = 0.0
    perso = np.ones(n_attr); perso[panne] = 0.0
    pi_panne, _ = pagerank(modele_gravite(D, a, PORTEE), AMORTISSEMENT, perso=perso)
    gain = (pi_panne - pi) / pi
    gain[panne] = np.nan
    autres = np.arange(n_attr) != panne
    print(f"en panne : {noms[panne]} (attente moyenne {attente[panne]:.0f} min, π = {pi[panne]:.4f})")
    for i in np.argsort(-np.nan_to_num(gain, nan=-9))[:5]:
        print(f"   + {100 * gain[i]:5.1f} %  {noms[i]:28s} ({categories[i]}, à {D[panne, i]:.0f} m)")
    print("   ...")
    for i in np.argsort(np.nan_to_num(gain, nan=9))[:4]:
        print(f"   {100 * gain[i]:+6.1f} %  {noms[i]:28s} ({categories[i]}, à {D[panne, i]:.0f} m)")
    voisins = np.argsort(D[panne])[1:4]
    part = P[panne, voisins].sum()
    print(f"   avant la panne, {100 * part:.0f} % des visiteurs qui sortaient de {noms[panne]} allaient vers ses "
          f"3 voisines ({', '.join(noms[i] for i in voisins)})")
    print(f"corrélation gain / distance à la panne : ρ = {spearmanr(gain[autres], D[panne, autres])[0]:+.2f}")
    for c in COULEURS:
        m = autres & np.array([x == c for x in categories])
        print(f"   gain moyen « {c:10s} » : {100 * np.mean(gain[m]):+.1f} %")

    # Un puits (comme l'exercice 2.2 du TP2) : sortie de l'attraction bloquée, ligne de P nulle.
    P_puits = P.copy(); P_puits[panne] = 0.0
    v = np.ones(n_attr) / n_attr
    masses = []
    for n in range(31):
        masses.append(v.sum()); v = v @ P_puits
    print(f"avec un puits : masse totale {masses[1]:.3f} après 1 pas, {masses[10]:.3f} après 10, "
          f"{masses[30]:.3f} après 30")

    # Chaîne absorbante : à chaque pas, le visiteur quitte le parc avec probabilité 1 - d.
    # Nombre moyen de visites de chaque attraction en partant des entrées : depart @ N, N = (I - dP)⁻¹.
    entree = depart_entrees()
    N = np.linalg.inv(np.eye(n_attr) - AMORTISSEMENT * P)
    visites = entree @ N
    ppr, _ = pagerank(P, AMORTISSEMENT, perso=entree)
    print(f"\nnombre moyen d'attractions faites avant de partir : {visites.sum():.3f} "
          f"(théorie 1/(1-d) = {1 / (1 - AMORTISSEMENT):.3f})")
    print(f"PageRank personnalisé (entrées) = (1-d) × visites ? écart max {np.abs(ppr - (1 - AMORTISSEMENT) * visites).max():.1e}")
    for libelle, h in [("entrée principale", 0.0), ("entrée des hôtels", 1.0)]:
        vis = depart_entrees(h) @ N
        top = np.argsort(-vis)[:3]
        print(f"   un visiteur venu par l'{libelle} fait le plus souvent : "
              + ", ".join(f"{noms[i]} ({vis[i]:.2f} fois)" for i in top))

    fig, ax = plt.subplots(figsize=(8, 5))
    ordre = [i for i in np.argsort(-np.nan_to_num(gain, nan=-9)) if i != panne]
    ax.bar(range(len(ordre)), 100 * gain[ordre], color=[COULEURS[categories[i]] for i in ordre])
    ax.set_xticks(range(len(ordre))); ax.set_xticklabels([noms[i] for i in ordre], rotation=90, fontsize=7)
    ax.set_ylabel("variation de π (%)"); ax.set_title(f"Si {noms[panne]} tombe en panne, où va la foule ?")
    plt.tight_layout(); plt.savefig(FIG + "4_panne.png", dpi=120); plt.close()


# =============================================================== 5. Vitesse de mélange
def partie_5(P_gravite):
    titre("5. En combien de pas un visiteur oublie-t-il par où il est entré ?")
    # (a) graphe des attractions (modèle de gravité, sans téléportation)
    valeurs = np.linalg.eigvals(P_gravite)
    modules = np.sort(np.abs(valeurs))[::-1]
    lam2 = modules[1]
    pi_stat, _ = loi_stationnaire(P_gravite, paresseuse=False)
    print(f"attractions : λ1 = {modules[0]:.6f}, |λ2| = {lam2:.4f} "
          f"(prévision log(0.01)/log|λ2| ≈ {np.log(0.01) / np.log(lam2):.1f} attractions)")
    courbes = {}
    for libelle, h in [("entrée principale", 0.0), ("entrée des hôtels", 1.0),
                       (f"les deux ({PART_HOTELS:.0%} hôtels)", PART_HOTELS)]:
        v = depart_entrees(h)
        courbe = []
        for _ in range(40):
            courbe.append(distance_variation_totale(v, pi_stat)); v = v @ P_gravite
        courbes[libelle] = courbe
        pas = next(n for n, x in enumerate(courbe) if x < 0.01)
        print(f"   départ par {libelle:26s} : distance à la loi stationnaire < 1 % après {pas} attractions")
    tv = courbes[f"les deux ({PART_HOTELS:.0%} hôtels)"]
    pente = np.polyfit(np.arange(10, 30), np.log(tv[10:30]), 1)[0]
    print(f"   décroissance mesurée par pas : ×{np.exp(pente):.4f}  (|λ2| = {lam2:.4f})")

    # (b) réseau de chemins : marche paresseuse au hasard
    A = reseau.matrice_adjacence(poids=False)
    deg = np.asarray(A.sum(axis=1)).ravel()
    S = sp.diags(1 / np.sqrt(deg)) @ A @ sp.diags(1 / np.sqrt(deg))   # même spectre que P, mais symétrique
    haut = np.sort(eigsh(S, k=2, which="LA", return_eigenvectors=False))[::-1]
    lam2_paresseux = (1 + haut[1]) / 2
    trou = 1 - lam2_paresseux
    pas_moyen = reseau.longueurs.mean()
    print(f"chemins : λ2 de la marche paresseuse = {lam2_paresseux:.6f}, trou spectral = {trou:.2e}")
    print(f"   temps de mélange ~ 1/trou = {1 / trou:,.0f} pas, soit environ "
          f"{1 / trou * pas_moyen / 2 / 1000:,.0f} km de marche (pas moyen {pas_moyen:.1f} m, un pas sur deux on reste sur place)")

    P = normaliser_lignes(A)
    pi_res = deg / deg.sum()
    v = depart_entrees(sur_reseau=True)
    tv_res, n_points = [], []
    for n in range(1, 400_001):
        v = 0.5 * (v + P.T @ v)
        if n % 2000 == 0:
            tv_res.append(distance_variation_totale(v, pi_res)); n_points.append(n)
    print(f"   distance à la loi stationnaire depuis les entrées : {tv_res[0]:.2f} après 2 000 pas, "
          f"{tv_res[49]:.2f} après 100 000, {tv_res[-1]:.2f} après 400 000")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for libelle, courbe in courbes.items():
        axes[0].semilogy(courbe, "o-", ms=3, label=f"depuis {libelle}")
    axes[0].semilogy(np.arange(40), tv[5] * lam2 ** (np.arange(40) - 5), "k--", label="|λ2|ⁿ")
    axes[0].set_xlabel("nombre d'attractions faites"); axes[0].set_ylabel("distance à la loi stationnaire")
    axes[0].set_title("graphe des attractions"); axes[0].legend()
    axes[1].semilogy(n_points, tv_res, "-", label="mesuré")
    axes[1].semilogy(n_points, tv_res[0] * lam2_paresseux ** (np.array(n_points) - n_points[0]), "k--", label="λ2ⁿ")
    axes[1].xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")   # 100k au lieu de 100000 (illisible)
    axes[1].set_xlabel("pas sur les chemins"); axes[1].set_title("réseau de chemins (marche paresseuse)")
    axes[1].legend(); plt.tight_layout(); plt.savefig(FIG + "5_melange.png", dpi=120); plt.close()


# =============================================================== 6. Itératif ou direct ?
def partie_6(P_gravite):
    titre("6. PageRank : puissance itérée ou système linéaire ? Rôle de l'amortissement")
    P = normaliser_lignes(reseau.matrice_adjacence(poids=False))
    print("     d   | itérations | prévu log(tol)/log(d) | puissance (s) | spsolve (s) | écart  | κ₁(I - dPᵀ) attractions | borne (1+d)/(1-d)")
    lignes = []
    for d in [0.5, 0.85, 0.95, 0.99, 0.999]:
        t0 = time.perf_counter(); pi_it, k = pagerank(P, d, tol=1e-10); t_it = time.perf_counter() - t0
        t0 = time.perf_counter(); pi_dir = pagerank_systeme(P, d); t_dir = time.perf_counter() - t0
        M = np.eye(n_attr) - d * P_gravite.T
        kappa = np.linalg.cond(M, 1)
        lignes.append((d, k, kappa))
        print(f"  {d:6.3f} | {k:10d} | {np.log(1e-10) / np.log(d):21.0f} | {t_it:13.3f} | {t_dir:11.3f} | "
              f"{np.abs(pi_it - pi_dir).sum():.0e} | {kappa:23.1f} | {(1 + d) / (1 - d):.1f}")

    d, k, kappa = map(np.array, zip(*lignes))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog(1 / (1 - d), k, "o-", label="itérations (réseau)")
    ax.loglog(1 / (1 - d), kappa, "s-", label="κ₁(I - dPᵀ) (attractions)")
    ax.loglog(1 / (1 - d), (1 + d) / (1 - d), "k--", label="borne (1+d)/(1-d)")
    ax.set_xlabel("1 / (1 - d)"); ax.legend(); ax.set_title("Plus d est proche de 1, plus c'est dur")
    plt.tight_layout(); plt.savefig(FIG + "6_amortissement.png", dpi=120); plt.close()


# =============================================================== 7. Arbre couvrant minimal
def partie_7():
    titre("7. Arbre couvrant minimal : quels chemins sont indispensables ?")
    n, aretes, w = reseau.n, reseau.aretes, reseau.longueurs
    t0 = time.perf_counter(); T_k = kruskal(n, aretes, w); t_k = time.perf_counter() - t0
    t0 = time.perf_counter(); T_p = prim(n, aretes, w); t_p = time.perf_counter() - t0
    G = nx.Graph()
    for (a, b), l in zip(aretes, w):
        G.add_edge(int(a), int(b), weight=l)
    ref = nx.minimum_spanning_tree(G).size(weight="weight")
    print(f"Kruskal : {len(T_k)} arêtes, {w[T_k].sum():.3f} m en {t_k * 1000:.0f} ms")
    print(f"Prim    : {len(T_p)} arêtes, {w[T_p].sum():.3f} m en {t_p * 1000:.0f} ms")
    print(f"networkx: {ref:.3f} m  | mêmes arêtes Kruskal/Prim ? {set(T_k) == set(T_p)}")
    print(f"l'arbre garde {w[T_k].sum() / w.sum():.1%} de la longueur des chemins "
          f"({w.sum() / 1000:.1f} km -> {w[T_k].sum() / 1000:.1f} km)")
    ponts = sum(1 for _ in nx.bridges(G))
    print(f"ponts (chemins sans alternative, présents dans TOUT arbre couvrant) : {ponts} / {len(aretes)}")

    arbre = sp.coo_matrix((np.r_[w[T_k], w[T_k]], (np.r_[aretes[T_k, 0], aretes[T_k, 1]],
                                                      np.r_[aretes[T_k, 1], aretes[T_k, 0]])), shape=(n, n)).tocsr()
    noeuds = [a.noeud for a in attractions]
    D_arbre = dijkstra(arbre, directed=False, indices=noeuds)[:, noeuds]
    iu = np.triu_indices(n_attr, 1)
    rapport = D_arbre[iu] / D[iu]
    pire = np.argmax(rapport)
    print(f"en ne gardant que l'arbre, les trajets entre attractions sont {rapport.mean():.2f} fois plus longs en moyenne")
    print(f"   pire cas : {noms[iu[0][pire]]} -> {noms[iu[1][pire]]} : {D[iu][pire]:.0f} m devient "
          f"{D_arbre[iu][pire]:.0f} m (×{rapport[pire]:.1f})")

    print("\ntemps sur des graphes plans aléatoires (Delaunay) :")
    print("        n |       m | Kruskal (s) | Prim (s) | networkx (s)")
    tailles, temps = [1000, 3000, 10_000, 30_000, 100_000], []
    for taille in tailles:
        ar, po = graphe_aleatoire_plan(taille)
        t0 = time.perf_counter(); tk = kruskal(taille, ar, po); a1 = time.perf_counter() - t0
        t0 = time.perf_counter(); tp = prim(taille, ar, po); a2 = time.perf_counter() - t0
        g = nx.Graph(); g.add_weighted_edges_from([(int(a), int(b), x) for (a, b), x in zip(ar, po)])
        t0 = time.perf_counter(); r = nx.minimum_spanning_tree(g).size(weight="weight"); a3 = time.perf_counter() - t0
        assert abs(po[tk].sum() - r) < 1e-9 and abs(po[tp].sum() - r) < 1e-9
        temps.append((a1, a2, a3))
        print(f"  {taille:7d} | {len(ar):7d} | {a1:11.3f} | {a2:8.3f} | {a3:.3f}")
    t = np.array(temps)
    for j, nom in enumerate(["Kruskal", "Prim", "networkx"]):
        print(f"pente log-log {nom:8s} : {np.polyfit(np.log(tailles), np.log(t[:, j]), 1)[0]:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1, 1.1]})
    hors = np.setdiff1d(np.arange(len(aretes)), T_k)
    axes[0].add_collection(LineCollection(reseau.xy[aretes[hors]], colors="tab:red", lw=0.8, label="retirés"))
    axes[0].add_collection(LineCollection(reseau.xy[aretes[T_k]], colors="k", lw=0.6, label="arbre"))
    axes[0].set_aspect("equal"); axes[0].set_xlim(-200, 420); axes[0].set_ylim(-470, 470); axes[0].axis("off")
    axes[0].legend(loc="lower left"); axes[0].set_title("Arbre couvrant minimal des chemins")
    for j, nom in enumerate(["Kruskal", "Prim", "networkx"]):
        axes[1].loglog(tailles, t[:, j], "o-", label=nom)
    axes[1].loglog(tailles, t[0, 0] * np.array(tailles) / tailles[0], "k--", label="pente 1")
    axes[1].set_xlabel("nombre de points"); axes[1].set_ylabel("temps (s)"); axes[1].legend()
    axes[1].set_title("Temps de calcul")
    plt.tight_layout(); plt.savefig(FIG + "7_arbre.png", dpi=120); plt.close()


# =============================================================== 8. Débit des attractions
def partie_8(pi):
    titre("8. Et si on tient compte du débit ? attente ≈ demande / débit")
    mu = charger_debits(attractions)                       # personnes par heure (théorique)
    mu_wiki = charger_debits(attractions, "debit_wikipedia_de")
    ok = ~np.isnan(mu)
    print(f"débit trouvé pour {ok.sum()} attractions sur {n_attr} "
          f"(manquent : {', '.join(noms[i] for i in np.where(~ok)[0])})")
    print(f"somme des débits : {np.nansum(mu):.0f} personnes par heure")

    # Demande sur chaque attraction : λ_i = N × π_i, avec N le nombre de « tours » demandés par heure
    # dans tout le parc. On ne connaît pas N, mais pour un CLASSEMENT on n'en a pas besoin :
    # le taux d'occupation ρ_i = λ_i / μ_i est proportionnel à π_i / μ_i.
    pi_cat, _ = pagerank(modele_gravite(D, attractivite, np.inf), AMORTISSEMENT)   # catégorie sans le plan
    a, m = attente[ok], mu[ok]
    print(f"\nSpearman avec l'attente réelle ({ok.sum()} attractions) :")
    print(f"  débit seul (1/μ)                        : {rho_p(1 / m, a)}")
    print(f"  catégorie seule (π sans plan)           : {rho_p(pi_cat[ok], a)}")
    print(f"  catégorie / débit                       : {rho_p(pi_cat[ok] / m, a)}")
    print(f"  plan + catégorie (π, portée 150 m)      : {rho_p(pi[ok], a)}")
    print(f"  plan + catégorie / débit (π / μ)        : {rho_p(pi[ok] / m, a)}")
    deux = ok & ~np.isnan(mu_wiki)
    print(f"  même chose avec les débits Wikipédia ({deux.sum()} attr.) : π/μ donne "
          f"{spearmanr(pi[deux] / mu_wiki[deux], attente[deux])[0]:+.3f}, "
          f"freizeitpark-welt donne {spearmanr(pi[deux] / mu[deux], attente[deux])[0]:+.3f}")

    # Pourquoi diviser par le débit n'aide pas : le parc a déjà donné un gros débit aux attractions populaires.
    print(f"\nSpearman(débit, attente) = {spearmanr(m, a)[0]:+.3f} : plus une attraction a de débit, PLUS on y attend")
    print("  catégorie   | nb | débit moyen | attente moyenne")
    for c in COULEURS:
        sel = np.array([categories[i] == c for i in np.where(ok)[0]])
        print(f"  {c:11s} | {sel.sum():2d} | {m[sel].mean():8.0f}    | {a[sel].mean():5.1f} min")
    sens = np.array([categories[i] == "sensations" for i in np.where(ok)[0]])
    print(f"  dans les « sensations » seules ({sens.sum()}) : Spearman(1/μ, attente) {rho_p(1 / m[sens], a[sens])}")
    print("\nρ de Spearman de π / μ^β avec l'attente, si les « sensations » attirent s fois plus que les « enfants » :")
    poids_s = [4, 10, 30, 100]
    print("   β    | " + " | ".join(f"s = {w:3d}" for w in poids_s))
    for beta in [0, 0.25, 0.5, 0.75, 1]:
        ligne = []
        for w in poids_s:
            att = np.array([dict(ATTRACTIVITE, sensations=w)[c] for c in categories])
            pi_w, _ = pagerank(modele_gravite(D, att, PORTEE), AMORTISSEMENT)
            ligne.append(spearmanr(pi_w[ok] / m ** beta, a)[0])
        print(f"   {beta:4.2f} | " + " | ".join(f"{r:+7.3f}" for r in ligne))

    # Goulot d'étranglement : la première attraction qui sature quand N augmente.
    # Elle sature quand N π_i = μ_i, donc pour N* = min μ_i / π_i (π renormalisé sur ces attractions).
    p = pi[ok] / pi[ok].sum()
    seuil = m / p
    print("\nles 5 attractions qui saturent en premier (N* = tours demandés par heure dans tout le parc) :")
    idx = np.where(ok)[0]
    for j in np.argsort(seuil)[:5]:
        i = idx[j]
        print(f"  {noms[i]:28s} μ = {m[j]:5.0f} p/h | part de la demande {p[j]:.3f} | "
              f"sature à N* = {seuil[j]:6.0f} | attente réelle {attente[i]:4.0f} min")

    # File M/M/1 : W = 1 / (μ - λ). Quand λ s'approche de μ, l'attente explose.
    rho = np.linspace(0, 0.98, 200)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(rho, rho / (1 - rho), "k")
    axes[0].set_xlabel("taux d'occupation ρ = λ / μ"); axes[0].set_ylabel("attente / temps d'un tour")
    axes[0].set_title("File M/M/1 : l'attente explose quand ρ → 1")
    x = pi[ok] / m * 1e4
    for c, coul in COULEURS.items():
        sel = np.array([categories[i] == c for i in idx])
        axes[1].scatter(x[sel], a[sel], c=coul, label=c, s=30)
    for j, i in enumerate(idx):
        if a[j] >= 14 or x[j] > np.sort(x)[-6]:
            axes[1].annotate(noms[i], (x[j], a[j]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    axes[1].set_xlabel("π / μ  (×10⁴) : demande divisée par le débit")
    axes[1].set_ylabel("attente moyenne réelle (min)")
    axes[1].set_title(f"Avec le débit : ρ de Spearman = {spearmanr(pi[ok] / m, a)[0]:.2f}")
    axes[1].legend()
    plt.tight_layout(); plt.savefig(FIG + "8_debit.png", dpi=120); plt.close()


if __name__ == "__main__":
    # Les données (variables globales utilisées par toutes les parties).
    reseau, nb_morceaux = charger_reseau()
    attractions, manquantes = charger_attractions(reseau)
    D = distances_a_pied(reseau, attractions)
    attente = np.array([a.attente for a in attractions])
    categories = [a.categorie for a in attractions]
    noms = [court(a.nom) for a in attractions]
    n_attr = len(attractions)
    attractivite = np.array([ATTRACTIVITE[c] for c in categories])
    # Les entrées : le point de chemin et l'attraction les plus proches de chaque entrée.
    pos_principale = np.array(en_metres(*ENTREE_PRINCIPALE))
    noeud_entree = int(np.argmin(np.linalg.norm(reseau.xy - pos_principale, axis=1)))
    attr_entree = int(np.argmin([np.linalg.norm(a.xy - pos_principale) for a in attractions]))
    # L'entrée des hôtels (quartier espagnol), réservée aux clients des hôtels du parc.
    pos_hotels = np.array(en_metres(*ENTREE_HOTELS))
    noeud_hotels = int(np.argmin(np.linalg.norm(reseau.xy - pos_hotels, axis=1)))
    attr_hotels = int(np.argmin([np.linalg.norm(a.xy - pos_hotels) for a in attractions]))

    partie_0()
    partie_1()
    P_gravite, pi_gravite = partie_2()
    partie_3()
    partie_4(P_gravite, pi_gravite)
    partie_5(P_gravite)
    partie_6(P_gravite)
    partie_7()
    partie_8(pi_gravite)
