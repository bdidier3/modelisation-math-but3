"""Chargement des données : le vrai réseau de chemins d'Europa-Park et ses attractions.

Sources (dans donnees/) :
- osm_europapark.json : export OpenStreetMap (requête dans requete_overpass.txt),
  © les contributeurs OpenStreetMap, licence ODbL.
- attente_moyenne_queue_times.csv : temps d'attente moyen de chaque attraction, sur
  toutes les années disponibles. Powered by Queue-Times.com.

Ce fichier transforme tout ça en :
- un GRAPHE DE CHEMINS (des milliers de points, chaque arête = un bout de chemin en mètres) ;
- une liste d'ATTRACTIONS, chacune accrochée au point de chemin le plus proche ;
- une matrice des DISTANCES À PIED entre attractions (plus court chemin sur le réseau).
"""
import csv
import json
import os
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "donnees")

# Types de chemins qu'un visiteur peut emprunter à pied. Je n'ai PAS mis "service" :
# ce sont surtout des allées de parking et des routes pour le personnel.
CHEMINS_PIETONS = {"footway", "pedestrian", "path", "steps", "living_street", "corridor"}
ACCES_INTERDITS = {"private", "no", "emergency", "permit"}
# Le contour OSM du parc contient aussi les parkings. Je garde seulement les chemins à
# moins de RAYON_VISITEURS mètres d'une attraction ou d'une zone thématique.
RAYON_VISITEURS = 120.0

# Correspondance faite À LA MAIN entre les noms Queue-Times (anglais) et OpenStreetMap
# (allemand), avec une catégorie pour chaque attraction. Les catégories ont été proposées
# avec l'IA, et j'en ai changé certaines moi-même. C'est un choix discutable : voir le
# README, partie « limites ».
#   nom Queue-Times : (noms possibles dans OSM, catégorie)
ATTRACTIONS = {
    "Voltron Nevera powered by Rimac": (["Voltron Nevera"], "sensations"),
    "WODAN - Timburcoaster": (["WODAN - Timburcoaster"], "sensations"),
    "ARTHUR": (["Arthur"], "famille"),
    "Eurosat - CanCan Coaster": (["Eurosat - CanCan Coaster"], "sensations"),
    "blue fire Megacoaster": (["blue fire Megacoaster"], "sensations"),
    "Silver Star": (["Silver Star"], "sensations"),
    "Matterhorn-Blitz": (["Matterhorn-Blitz", "Matterhorn Blitz"], "sensations"),
    "Swiss Bob Run": (["Schweizer Bobbahn"], "sensations"),
    "Euro-Mir": (["Euro-Mir", "Euro Mir"], "sensations"),
    "Fjord-Rafting": (["Fjord-Rafting"], "famille"),
    "Alpine Express 'Enzian'": (["Alpenexpress „Enzian“"], "famille"),
    "Water rollercoaster Poseidon": (["Wasserachterbahn Poseidon", "Poseidon"], "sensations"),
    "Atlantica SuperSplash": (["Atlantica SuperSplash"], "sensations"),
    "Pirates in Batavia": (["Piraten in Batavia"], "famille"),
    "Volo da Vinci": (["Volo da Vinci"], "famille"),
    "Pegasus": (["Pegasus"], "famille"),
    "Euro-Tower": (["Euro-Tower"], "calme"),
    "Tirol Log Flume": (["Tiroler Wildwasserbahn"], "famille"),
    "Snorri Touren": (["Snorri Touren"], "famille"),
    "Ba-a-a Express": (["Ba-a-a Express"], "enfants"),
    "GRAND PRIX EDventure": (["Ed & Edda - Grand Prix EDventure"], "famille"),
    "'Bellevue' Ferris Wheel": (["Riesenrad Bellevue"], "calme"),
    "Arena of Football - Be Part of It!": (["Arena of Football - Be Part of It!"], "calme"),
    "Dancing Dingie": (["Dancing Dingie"], "enfants"),
    "Kolumbusjolle": (["Kolumbusjolle"], "enfants"),
    "Poppy Towers": (["Poppy Towers"], "enfants"),
    "Vienna Wave Swing - 'Glückspilz'": (["Wiener Wellenflieger - Glückspilz"], "famille"),
    "Vindjammer": (["Vindjammer"], "famille"),
    "Jim Button – Journey through Morrowland": (["Jim Knopf – Reise durch Lummerland"], "enfants"),
    "Josefina’s Magical Imperial Journey": (["Josefinas kaiserliche Zauberreise"], "famille"),
    "Atlantis Adventure": (["Abenteuer Atlantis"], "famille"),
    "Castello dei Medici": (["Castello dei Medici"], "calme"),
    "Old Mac Donald's Tractor Fun": (["Old Mac Donald's Tractor Fun"], "enfants"),
    "Whale Adventures - Northern Lights": (["Whale Adventures - Northern Lights",
                                            "Whales Adventures - Northern Lights"], "famille"),
    "Cassandra's Curse": (["Fluch der Kassandra"], "calme"),
    "Liechtenstein Balloon Ride": (["Liechtensteiner Ballonfahrt"], "enfants"),
    "Madame Freudenreich Curiosités": (["Madame Freudenreich Curiosités"], "calme"),
    "Tower Tow": (["Tower Tow"], "enfants"),
}

# L'entrée principale : les caisses (« Kasse/Haupteingang ») à côté de la gare EP-Express
# « Alexanderplatz », sur le chemin qui vient de la fontaine Brunnen der Begegnung. J'ai pointé
# l'entrée moi-même sur une carte, puis j'ai relevé ses coordonnées sur openstreetmap.org.
# (Avant, je prenais la zone Deutschland d'OpenStreetMap, environ 145 m plus à l'est.)
ENTREE_PRINCIPALE = (48.268837, 7.721774)   # (latitude, longitude)

# La deuxième entrée : l'entrée des hôtels, dans le quartier espagnol, juste au nord de
# l'hôtel Castillo Alcazar. Elle n'est utilisée QUE par les clients des hôtels du parc, donc
# par une petite partie des visiteurs. L'export OpenStreetMap ne contient pas les portes :
# j'ai pointé l'entrée moi-même sur une carte, puis converti ce point en latitude/longitude
# en calant la carte sur 4 attractions connues (Snorri Touren, Tiroler Wildwasserbahn,
# Alpenexpress Enzian, Atlantica SuperSplash : écart de 2 à 4 m après calage).
ENTREE_HOTELS = (48.261135, 7.722748)       # (latitude, longitude)
# Part des visiteurs qui entrent par l'entrée des hôtels. Je ne connais pas la vraie
# valeur : 10 % est une HYPOTHÈSE de référence, et la partie 3 la fait varier de 0 à 30 %.
PART_HOTELS = 0.10


def lire_osm():
    """Éléments de l'export OpenStreetMap. Lu en UTF-8 : sinon, sous Windows, les noms avec
    accents ou guillemets (« Glückspilz », « Josefinas ») sont mal lus et ne sont plus reconnus."""
    with open(os.path.join(DOSSIER, "osm_europapark.json"), encoding="utf-8") as f:
        return json.load(f)["elements"]


def en_metres(lat, lon, lat0=48.265, lon0=7.72):
    """Lat/lon -> mètres (x vers l'est, y vers le nord). Sur 1 km, c'est largement assez précis."""
    x = (np.asarray(lon) - lon0) * np.cos(np.radians(lat0)) * 111_320
    y = (np.asarray(lat) - lat0) * 110_540
    return x, y


@dataclass
class Reseau:
    xy: np.ndarray            # (N, 2) position de chaque point de chemin, en mètres
    aretes: np.ndarray        # (M, 2) indices des deux points de chaque bout de chemin
    longueurs: np.ndarray     # (M,) longueur de chaque bout de chemin, en mètres
    contour: np.ndarray       # contour du parc, en mètres

    @property
    def n(self):
        return len(self.xy)

    def matrice_adjacence(self, poids=True):
        """Matrice creuse symétrique : longueur du chemin (ou 1) entre deux points voisins."""
        v = self.longueurs if poids else np.ones(len(self.aretes))
        i, j = self.aretes[:, 0], self.aretes[:, 1]
        return coo_matrix((np.r_[v, v], (np.r_[i, j], np.r_[j, i])), shape=(self.n, self.n)).tocsr()


@dataclass
class Attraction:
    nom: str
    categorie: str
    attente: float            # attente moyenne Queue-Times, en minutes
    xy: np.ndarray            # position en mètres
    noeud: int                # point du réseau le plus proche
    ecart_accroche: float     # distance entre l'attraction et ce point, en mètres


def _contour_du_parc(elements):
    for e in elements:
        t = e.get("tags", {})
        if t.get("tourism") == "theme_park" and t.get("name") == "Europa-Park":
            return np.array(en_metres([p["lat"] for p in e["geometry"]],
                                      [p["lon"] for p in e["geometry"]])).T
    raise ValueError("contour du parc introuvable")


def _reperes_visiteurs(elements):
    """Positions des attractions et des zones thématiques : les endroits où vont les visiteurs."""
    noms = {n for noms_osm, _ in ATTRACTIONS.values() for n in noms_osm}
    points = [_position_osm(e) for e in elements
              if e.get("tags", {}).get("attraction") == "theme_area"
              or (e.get("tags", {}).get("name") in noms and "attraction" in e.get("tags", {}))]
    return np.array(en_metres(*np.array(points).T)).T


def charger_reseau(elements=None):
    """Construit le graphe des chemins piétons DANS le parc, et garde la plus grande partie connexe."""
    if elements is None:
        elements = lire_osm()
    contour = _contour_du_parc(elements)
    dedans = Path(contour)

    index, positions, aretes = {}, [], []
    for e in elements:
        t = e.get("tags", {})
        if (e["type"] != "way" or t.get("highway") not in CHEMINS_PIETONS
                or t.get("access") in ACCES_INTERDITS):
            continue
        x, y = en_metres([p["lat"] for p in e["geometry"]], [p["lon"] for p in e["geometry"]])
        for k, id_osm in enumerate(e["nodes"]):
            if id_osm not in index:
                index[id_osm] = len(positions)
                positions.append((x[k], y[k]))
        for a, b in zip(e["nodes"], e["nodes"][1:]):
            aretes.append((index[a], index[b]))

    xy = np.array(positions)
    aretes = np.array(aretes)
    # On ne garde que les bouts de chemin dont les deux extrémités sont dans le parc
    # ET près d'un endroit fréquenté par les visiteurs (pas dans les parkings).
    reperes = _reperes_visiteurs(elements)
    proche = np.min(np.linalg.norm(xy[:, None, :] - reperes[None, :, :], axis=2), axis=1) < RAYON_VISITEURS
    ok = dedans.contains_points(xy) & proche
    garde = ok[aretes[:, 0]] & ok[aretes[:, 1]]
    aretes = aretes[garde & (aretes[:, 0] != aretes[:, 1])]

    # Plus grande composante connexe : un visiteur ne peut pas atteindre les autres morceaux.
    N = len(xy)
    adj = coo_matrix((np.ones(len(aretes)), (aretes[:, 0], aretes[:, 1])), shape=(N, N))
    nb, etiquette = connected_components(adj, directed=False)
    tailles = np.bincount(etiquette[np.unique(aretes)], minlength=nb)
    principale = np.argmax(tailles)
    nb = int(np.sum(tailles > 0))                           # morceaux de chemin séparés
    utiles = np.where(etiquette == principale)[0]
    renumero = -np.ones(N, dtype=int)
    renumero[utiles] = np.arange(len(utiles))
    aretes = renumero[aretes]
    aretes = aretes[(aretes >= 0).all(axis=1)]
    aretes = np.unique(np.sort(aretes, axis=1), axis=0)     # supprime les doublons
    xy = xy[utiles]
    longueurs = np.linalg.norm(xy[aretes[:, 0]] - xy[aretes[:, 1]], axis=1)
    return Reseau(xy, aretes, longueurs, contour), nb


def _position_osm(e):
    if e["type"] == "node":
        return e["lat"], e["lon"]
    if "geometry" in e:
        return (np.mean([p["lat"] for p in e["geometry"]]),
                np.mean([p["lon"] for p in e["geometry"]]))
    b = e["bounds"]
    return (b["minlat"] + b["maxlat"]) / 2, (b["minlon"] + b["maxlon"]) / 2


def charger_attractions(reseau, elements=None):
    """Associe chaque attraction Queue-Times à sa position OSM, puis au point de chemin le plus proche."""
    if elements is None:
        elements = lire_osm()
    attentes = {}
    with open(os.path.join(DOSSIER, "attente_moyenne_queue_times.csv"), encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            attentes[ligne["attraction"]] = float(ligne["attente_moyenne_min"])

    dedans = Path(reseau.contour)
    liste, manquantes = [], []
    for nom, (noms_osm, categorie) in ATTRACTIONS.items():
        trouves = [_position_osm(e) for e in elements
                   if e.get("tags", {}).get("name") in noms_osm and "attraction" in e.get("tags", {})]
        if not trouves or nom not in attentes:
            manquantes.append(nom)
            continue
        lat, lon = np.mean(trouves, axis=0)
        xy = np.array(en_metres(lat, lon))
        if not dedans.contains_point(xy):
            manquantes.append(nom)
            continue
        d = np.linalg.norm(reseau.xy - xy, axis=1)
        liste.append(Attraction(nom, categorie, attentes[nom], xy, int(np.argmin(d)), float(d.min())))
    return liste, manquantes


def zones(elements=None):
    """Position des zones thématiques (pays) du parc, pour les étiquettes des cartes."""
    if elements is None:
        elements = lire_osm()
    return {e["tags"]["name"]: np.array(en_metres(e["lat"], e["lon"]))
            for e in elements
            if e.get("tags", {}).get("attraction") == "theme_area" and e["type"] == "node"}


def distances_a_pied(reseau, attractions):
    """Plus court chemin (Dijkstra, scipy) entre chaque paire d'attractions, en mètres."""
    noeuds = [a.noeud for a in attractions]
    D = dijkstra(reseau.matrice_adjacence(), directed=False, indices=noeuds)
    return D[:, noeuds]


def charger_debits(attractions, colonne="debit_retenu_pers_h"):
    """Débit théorique (personnes par heure) de chaque attraction, NaN si on ne l'a pas trouvé.

    Les chiffres viennent de sites de fans (freizeitpark-welt.de, Wikipédia en allemand),
    pas du parc lui-même : la source de chaque ligne est dans donnees/debits_theoriques.csv.
    """
    with open(os.path.join(DOSSIER, "debits_theoriques.csv"), encoding="utf-8") as f:
        lignes = {l["attraction"]: l[colonne] for l in csv.DictReader(f)}
    return np.array([float(lignes[a.nom]) if lignes.get(a.nom) else np.nan for a in attractions])
