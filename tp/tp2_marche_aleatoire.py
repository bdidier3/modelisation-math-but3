"""TP2 - La marche aléatoire : matrices de transition, PageRank, modèle de langue.

Idée centrale : un graphe = une matrice ; une marche aléatoire = multiplier un vecteur
de probabilités par cette matrice, encore et encore. Ça converge vers une distribution
stationnaire qui ne dépend plus du départ.
"""
import os
import sys
import unicodedata
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

# Chemin absolu : le script marche quel que soit le dossier d'où on le lance.
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "")
os.makedirs(FIG, exist_ok=True)
# Sous Windows, la console n'est pas toujours en UTF-8 : sans ça, afficher π ou λ plante.
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- Étape 1 : graphe -> matrice
PAGES = ["accueil", "cours", "tp", "exos", "biblio", "contact", "plan"]
LIENS = [("accueil","cours"),("accueil","tp"),("accueil","plan"),("cours","tp"),("cours","exos"),
         ("tp","exos"),("tp","accueil"),("exos","tp"),("biblio","cours"),("biblio","accueil"),
         ("contact","accueil"),("plan","accueil"),("plan","cours"),("plan","tp"),
         ("plan","biblio"),("plan","contact")]
index = {nom: i for i, nom in enumerate(PAGES)}

# Matrice d'adjacence : A[i, j] = 1 s'il y a un lien de la page i vers la page j.
A = np.zeros((len(PAGES), len(PAGES)))
for d, a in LIENS:
    A[index[d], index[a]] = 1

# Matrice de transition : on divise CHAQUE LIGNE par sa somme -> chaque ligne est une loi de
# probabilité ("depuis la page i, proba d'aller en j"). Normaliser par colonnes = erreur classique.
P = A / A.sum(axis=1, keepdims=True)
print("lignes somment à 1 :", np.allclose(P.sum(axis=1), 1))
print("colonnes (aucune raison de valoir 1) :", P.sum(axis=0).round(3))

# ---------------------------------------------------------------- Étape 2 : où est-on après n pas ?
# Si v = loi de la position actuelle, alors v @ P = loi au pas suivant ; après n pas : v @ P^n.
depart = np.zeros(len(PAGES)); depart[index["contact"]] = 1.0     # on part de "contact" à coup sûr
for n in [1, 2, 5, 10, 30]:
    print(f"n={n:2d}", (depart @ np.linalg.matrix_power(P, n)).round(4))

# Départ différent (uniforme) -> même résultat : la marche "oublie" d'où elle vient.
unif = np.ones(len(PAGES)) / len(PAGES)
a = depart @ np.linalg.matrix_power(P, 30)
b = unif   @ np.linalg.matrix_power(P, 30)
print(f"écart entre les deux départs à n=30 : {np.abs(a-b).max():.2e}")
# (C'est la puissance itérée du TP1 : on converge vers le vecteur propre à gauche, valeur propre 1.)

# Puits : une page sans lien sortant -> ligne nulle -> la probabilité "fuit".
A_p = A.copy(); A_p[index["contact"]] = 0
s = A_p.sum(axis=1, keepdims=True)
P_p = np.divide(A_p, s, out=np.zeros_like(A_p), where=s > 0)      # évite la division par 0
for n in [1, 10, 100]:
    print(f"puits, n={n:3d} : masse = {(unif @ np.linalg.matrix_power(P_p, n)).sum():.6f}")

# ---------------------------------------------------------------- Étape 3 : PageRank
def pagerank(P, amortissement=0.85, iterations=200, tolerance=1e-12):
    """À chaque pas : avec proba d on suit un lien, avec proba 1-d on saute sur une page au hasard.
    Le saut règle le problème des puits et des groupes de pages dont on ne sort pas."""
    n = P.shape[0]
    v = np.ones(n) / n
    for k in range(iterations):
        suivant = amortissement * (v @ P) + (1 - amortissement) / n
        if np.abs(suivant - v).max() < tolerance:   # a-t-on convergé ?
            return suivant, k + 1
        v = suivant
    return v, iterations

rangs, it = pagerank(P)
print(f"PageRank : {it} itérations, somme = {rangs.sum():.6f}")
for nom, sc in sorted(zip(PAGES, rangs), key=lambda c: -c[1]):
    print(f"  {nom:8s} {sc:.4f}")
# accueil et tp ont 4 liens entrants chacun, mais tp est mieux classé : la QUALITÉ des liens compte.

for d in [0.5, 0.85, 0.99]:
    r, i = pagerank(P, d)
    print(f"d={d} : {i:3d} itérations, écart max-min {r.max()-r.min():.4f}")   # contraste vs vitesse

# Piège : normaliser par colonnes donne un classement faux SANS aucune erreur.
faux, _ = pagerank(A / A.sum(axis=0, keepdims=True))
print("correct :", [PAGES[i] for i in np.argsort(-rangs)][:3], "| faux :", [PAGES[i] for i in np.argsort(-faux)][:3])

# Comparaison avec la bibliothèque de référence.
G = nx.DiGraph(); G.add_nodes_from(PAGES); G.add_edges_from(LIENS)
ref = nx.pagerank(G, alpha=0.85, tol=1e-12)
print("écart avec networkx :", f"{max(abs(ref[p]-rangs[index[p]]) for p in PAGES):.2e}")

# ---------------------------------------------------------------- Étape 4 : même objet sur du texte
CORPUS = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""

def nettoyer(t):
    """minuscules, sans accents, tout ce qui n'est pas a-z devient un espace."""
    sans = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
    return "".join(c if c.isalpha() and c.isascii() else " " for c in sans)

propre = " ".join(nettoyer(CORPUS).split())        # split/join : espaces multiples -> un seul
alphabet = sorted(set(propre))
position = {c: i for i, c in enumerate(alphabet)}
print("corpus :", len(propre), "caractères | alphabet :", len(alphabet), "symboles")

# Les "pages" sont des caractères, les "liens" sont des couples (caractère, suivant).
comptes = np.zeros((len(alphabet), len(alphabet)))
for avant, apres in zip(propre, propre[1:]):
    comptes[position[avant], position[apres]] += 1
sommes = comptes.sum(axis=1, keepdims=True)
M = np.divide(comptes, sommes, out=np.zeros_like(comptes), where=sommes > 0)   # lignes = lois

plt.figure(figsize=(6, 5)); plt.imshow(M, cmap="viridis")
plt.xticks(range(len(alphabet)), alphabet, fontsize=7); plt.yticks(range(len(alphabet)), alphabet, fontsize=7)
plt.title("M[a,b] = proba que b suive a"); plt.colorbar(); plt.savefig(FIG + "tp2_bigrammes.png"); plt.close()

for l in ["q", "u", " "]:
    ligne = M[position[l]]; top = np.argsort(-ligne)[:3]
    print(f"après {l!r} :", ", ".join(f"{alphabet[i]!r} {ligne[i]:.2f}" for i in top))   # 'q' -> 'u' à 100 %

# ---------------------------------------------------------------- Étape 5 : générer + entropie
def generer(depart=" ", longueur=120, temperature=1.0, graine=0):
    """Marche aléatoire sur M. temperature<1 : on s'accroche aux transitions probables ;
    temperature>1 : on aplatit la loi (plus de hasard) - même réglage que dans les LLM."""
    rng = np.random.default_rng(graine)
    out = [depart]
    for _ in range(longueur - 1):
        ligne = M[position[out[-1]]]
        if ligne.sum() == 0:
            out.append(" "); continue
        if temperature != 1.0:
            w = np.where(ligne > 0, ligne ** (1 / temperature), 0.0)
            ligne = w / w.sum()
        out.append(alphabet[rng.choice(len(alphabet), p=ligne)])
    return "".join(out)

for T in [0.3, 1.0, 3.0]:
    print(f"T={T} : {generer(temperature=T)!r}")

# Entropie (bits/caractère) = incertitude moyenne sur le prochain caractère.
freq = sommes.ravel() / sommes.sum()
cond = sum(freq[i] * -np.sum(M[i][M[i] > 0] * np.log2(M[i][M[i] > 0]))
           for i in range(len(alphabet)) if (M[i] > 0).any())
marg = -np.sum(freq[freq > 0] * np.log2(freq[freq > 0]))
print(f"uniforme {np.log2(len(alphabet)):.4f} | fréquences {marg:.4f} | bigrammes {cond:.4f} bits/car")
print(f"perplexité du modèle = 2^entropie = {2**cond:.2f}")
