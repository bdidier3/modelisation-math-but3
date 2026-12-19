"""Arbre couvrant de poids minimal : Kruskal et Prim, codés à la main.

Un arbre couvrant relie tous les points avec le moins de longueur de chemin possible, sans
boucle. Sur le parc, ça répond à : « quels chemins sont indispensables, et lesquels sont
juste des raccourcis ? »
"""
import heapq
import numpy as np


class UnionFind:
    """Ensembles disjoints : dit très vite si deux points sont déjà reliés."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.rang = [0] * n

    def racine(self, x):
        # Compression de chemin : on raccroche directement x à sa racine pour aller plus vite après.
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def unir(self, a, b):
        """Relie les ensembles de a et b. Renvoie False s'ils étaient déjà reliés (= boucle)."""
        ra, rb = self.racine(a), self.racine(b)
        if ra == rb:
            return False
        if self.rang[ra] < self.rang[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rang[ra] == self.rang[rb]:
            self.rang[ra] += 1
        return True


def kruskal(n, aretes, poids):
    """Trie les arêtes de la plus courte à la plus longue, et garde celles qui ne font pas de boucle.

    Renvoie les indices des arêtes gardées. Coût : le tri, soit O(m log m).
    """
    uf = UnionFind(n)
    gardees = []
    for k in np.argsort(poids, kind="stable"):
        a, b = aretes[k]
        if uf.unir(int(a), int(b)):
            gardees.append(int(k))
            if len(gardees) == n - 1:
                break
    return np.array(gardees)


def prim(n, aretes, poids, depart=0):
    """Fait grandir un arbre depuis `depart`, en ajoutant toujours l'arête la plus courte qui sort de l'arbre.

    Utilise un tas (heapq) : coût O(m log n). Renvoie les indices des arêtes gardées.
    """
    voisins = [[] for _ in range(n)]
    for k, (a, b) in enumerate(aretes):
        voisins[a].append((poids[k], b, k))
        voisins[b].append((poids[k], a, k))
    dans_arbre = np.zeros(n, dtype=bool)
    dans_arbre[depart] = True
    tas = list(voisins[depart])
    heapq.heapify(tas)
    gardees = []
    while tas and len(gardees) < n - 1:
        w, b, k = heapq.heappop(tas)
        if dans_arbre[b]:
            continue                      # cette arête ferait une boucle, on la jette
        dans_arbre[b] = True
        gardees.append(k)
        for arete in voisins[b]:
            if not dans_arbre[arete[1]]:
                heapq.heappush(tas, arete)
    return np.array(gardees)


def graphe_aleatoire_plan(n, graine=0):
    """Graphe « qui ressemble à un réseau de chemins » : n points au hasard reliés par une
    triangulation de Delaunay (planaire, environ 3n arêtes). Sert à mesurer les temps de calcul."""
    from scipy.spatial import Delaunay
    xy = np.random.default_rng(graine).random((n, 2))
    triangles = Delaunay(xy).simplices
    aretes = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]])
    aretes = np.unique(np.sort(aretes, axis=1), axis=0)
    poids = np.linalg.norm(xy[aretes[:, 0]] - xy[aretes[:, 1]], axis=1)
    return aretes, poids
