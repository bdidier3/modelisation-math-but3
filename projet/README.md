# ParkRank : peut-on deviner où sera la foule à Europa-Park juste avec le plan ?

**J'applique les marches aléatoires, PageRank et l'arbre couvrant minimal au vrai réseau de
chemins d'Europa-Park, et je compare ce que ça prédit aux vrais temps d'attente.**

## La question de départ

Au TP2, PageRank classait des pages web à partir de leurs liens. Je me suis demandé si on
pouvait faire pareil avec un parc d'attractions : **est-ce que le plan du parc (où sont les
attractions, comment les chemins les relient) suffit à deviner lesquelles auront le plus de
monde ?**

Pour vérifier, j'ai besoin de deux choses réelles :

- **le vrai plan** : les chemins piétons et la position des attractions, pris sur
  OpenStreetMap (3 328 points de chemin, 22,8 km de chemins, 38 attractions) ;
- **les vraies attentes** : le temps d'attente moyen de chaque attraction, mesuré sur
  plusieurs années par Queue-Times.

Dans la partie 8, j'ajoute une troisième donnée : **le débit théorique** de chaque attraction
(personnes par heure), trouvé sur des sites de fans.

Je pose ensuite 8 questions, une par partie.

## Lancer le projet

```bash
pip install -r requirements.txt     # depuis la racine du dépôt
python projet/experiences.py        # environ 1 min 15, les graphiques vont dans projet/figures/
```

Le script marche depuis n'importe quel dossier, et sous Windows aussi (fichiers lus en UTF-8).

Les données sont déjà dans `donnees/`, il n'y a rien à télécharger.

## Les fichiers

| Fichier | Ce qu'il fait |
|---|---|
| `donnees.py` | Lit l'export OpenStreetMap et construit le graphe des chemins. Associe chaque attraction à son temps d'attente (j'ai fait la correspondance des noms anglais et allemands à la main). Calcule les distances à pied entre attractions avec Dijkstra. Contient aussi la position des deux entrées (principale et hôtels), que j'ai pointées moi-même sur une carte. |
| `markov.py` | Matrice de transition, PageRank par puissance itérée (avec personnalisation et gestion des puits), PageRank par système linéaire, loi stationnaire, modèle de gravité. |
| `arbres.py` | Kruskal (avec union-find) et Prim (avec un tas), codés à la main, plus un générateur de graphes aléatoires pour mesurer les temps. |
| `experiences.py` | Les 8 parties ci-dessous, dans l'ordre. |
| `donnees/` | Export OpenStreetMap (avec la requête utilisée), CSV des attentes moyennes Queue-Times, et CSV des débits théoriques avec la source de chaque chiffre. |

### Ce que j'ai dû nettoyer dans les données

- Le contour du parc dans OpenStreetMap contient aussi **les parkings**. J'ai enlevé les
  routes de service (allées de parking, routes du personnel) et les chemins privés, et j'ai
  gardé seulement les chemins à moins de 120 m d'une attraction ou d'une zone. Sans ça, la
  distance max entre deux attractions passait de 1,2 km à 2,2 km, parce que le calcul
  « passait par le parking ».
- Les chemins forment 15 morceaux séparés. Je garde le plus grand, qui contient toutes les
  attractions.
- Chaque attraction est accrochée au point de chemin le plus proche, à 29 m au maximum.
- Le Voletarium n'est pas dans OpenStreetMap sous ce nom, donc il n'est pas dans l'étude.
  J'ai aussi enlevé les doublons Queue-Times (files « VirtualLine », Eurosat Coastiality
  qui est la même attraction qu'Eurosat en réalité virtuelle).

---

## Résultats

### 1. Le plan tout seul : une marche au hasard sur les chemins

Un visiteur avance d'un point de chemin à un point voisin, au hasard. C'est la marche
aléatoire du TP2, mais sur un vrai graphe.

| Mesure | Résultat |
|---|---|
| Loi stationnaire par puissance itérée | 471 678 itérations (31 s) |
| Écart avec la formule π = degré / 2m | 5,8·10⁻¹¹ |
| Mon PageRank (d = 0,85) comparé à networkx | écart de 4·10⁻¹² |
| Probabilité autour des attractions vs attente réelle | ρ de Spearman = −0,24 (p = 0,15, donc rien) |

![plan seul](figures/1_plan_seul.png)

**Ce que ça veut dire.** Sur un graphe non orienté, la loi stationnaire est connue
d'avance : π = degré / 2m. Je l'ai vérifié à 10⁻¹¹ près. Donc la marche au hasard sur le
plan ne dit rien d'autre que « combien de chemins partent de ce point ».

En regardant la carte, on voit pourquoi c'est encore pire que ça : **presque tous les
points ont un degré de 2**, parce qu'OpenStreetMap dessine un virage avec plein de petits
points. La probabilité d'un endroit dépend donc surtout de **combien de points le
cartographe a mis pour dessiner la courbe**, pas de la vraie géographie. Pas étonnant que
ça ne prédise rien.

Il fallait aussi faire attention à un piège du TP2 : si le graphe était biparti, la marche
pourrait osciller et ne jamais converger. Il ne l'est pas, mais j'utilise quand même une
marche « paresseuse » ((I + P)/2), qui a la même loi stationnaire et converge toujours.

**Conclusion : le plan tout seul ne suffit pas.** Il faut dire au modèle ce qui attire les
visiteurs.

### 2. Le modèle de gravité : attirante ET proche

Je change d'échelle : les nœuds sont maintenant les 38 attractions. Depuis une attraction,
le visiteur choisit la suivante avec une probabilité proportionnelle à
**attractivité × e^(−distance à pied / portée)**. C'est un « modèle de gravité » : on va
plutôt vers ce qui attire et ce qui est proche. J'ai fixé l'attractivité par catégorie
(sensations 4, famille 2, enfants 1, calme 1) et la portée à 150 m.

Mon PageRank redonne celui de networkx à 3,6·10⁻¹² près. Mais la vraie question, c'est :
**est-ce que ça prédit les attentes ?**

| Modèle | ρ de Spearman avec l'attente réelle | p-value |
|---|---|---|
| Catégorie seule (sans aucun plan) | **+0,78** | < 0,001 |
| Plan seul (toutes les attractions aussi attirantes), portée 150 m | **−0,37** | 0,02 |
| Plan + catégorie, portée 150 m | +0,49 | 0,002 |
| Plan + catégorie, portée 800 m | +0,69 | < 0,001 |
| Seulement les attractions « sensations » (10), portée 150 m | +0,18 | 0,61 (rien) |

La p-value dit à quel point un ρ pareil pourrait arriver par hasard s'il n'y avait aucun
lien. Avec 38 attractions, en dessous de 0,05 on peut commencer à y croire ; à 0,61, non.

![pagerank vs attente](figures/2_pagerank_vs_attente.png)
![portée](figures/2_portee.png)

**Le résultat qui m'a le plus surpris : ajouter le plan fait moins bien que ne pas le
mettre.** Plus la portée est grande, donc plus on « oublie » les distances, plus on se
rapproche du score de la catégorie seule (0,78). Et le plan tout seul est même **négatif**
(−0,37). Les attractions bien placées au centre, entourées d'autres, ont plutôt **moins**
d'attente.

Mon explication : les grosses montagnes russes (blue fire, Wodan, Arthur) sont **au bord du
parc**, parce qu'elles prennent beaucoup de place. Elles sont « mal placées » pour la marche
aléatoire, mais ce sont celles où on attend le plus. On le voit bien sur le nuage de points :
blue fire a l'un des plus petits π mais 24 min d'attente. À l'inverse, Atlantis Adventure est
au milieu de la zone Grèce, entourée de grosses attractions, et le modèle la classe 7ᵉ alors
qu'on n'y attend que 2 min.

**Et même à l'intérieur des « sensations »**, la position n'explique presque rien (ρ ≈ 0,2
sur 10 attractions, ce qui n'est pas significatif).

**Pourquoi le modèle ne peut pas marcher parfaitement** : PageRank estime combien de
visiteurs **veulent** aller à une attraction (la demande). Mais le temps d'attente, c'est la
demande **divisée par le débit** de l'attraction (combien de personnes elle fait passer par
heure). Une attraction très demandée mais avec un gros débit aura peu d'attente. J'ai
cherché les débits après coup : c'est la partie 8.

**Attention à ma propre méthode** : la catégorie, c'est moi qui l'ai donnée, et je savais
déjà quelles attractions sont des grosses montagnes russes. Le 0,78 est donc un peu
« facile ». Ce qui compte, c'est la comparaison : à catégorie égale, le plan n'ajoute rien.

### 3. Personnalisation : famille ou sensations

Le vecteur de personnalisation (vu au TP2) dit où les visiteurs « réapparaissent ». Je fais
3 profils avec des goûts différents.

| Comparaison | τ de Kendall | Top 10 en commun |
|---|---|---|
| famille vs sensations | −0,46 | 0 / 10 |
| famille vs moyen | −0,29 | 0 / 10 |
| sensations vs moyen | +0,82 | 8 / 10 |

![profils](figures/3_profils.png)

Les classements « famille » et « sensations » sont presque opposés, et n'ont **aucune**
attraction en commun dans leur top 10. Le profil « sensations » est celui qui colle le mieux
aux vraies attentes (ρ = +0,62, p < 0,001), et le profil « famille » est même négatif (−0,56, p < 0,001). Ça
voudrait dire que **les files d'attente sont surtout faites par les amateurs de sensations**,
ce qui paraît logique.

**Attention à bien lire le graphique.** La longueur d'une barre n'est **pas** un « niveau de
sensations ». Dans mon modèle, toutes les attractions à sensations ont exactement le même
poids (4), je ne dis nulle part que Matterhorn-Blitz est plus forte que Voltron. La barre
donne la part du temps qu'un visiteur du profil passe à cette attraction. La seule chose
qui les départage, c'est **leur place sur le plan** :

| Attraction | 3 attractions à sensations les plus proches (à pied) | Σ exp(−d/150) |
|---|---|---|
| Matterhorn-Blitz | Swiss Bob Run 150 m, Eurosat 150 m, Voltron 218 m | 1,38 |
| Swiss Bob Run | Matterhorn-Blitz 150 m, Eurosat 198 m, Voltron 245 m | 1,19 |
| Voltron Nevera | Matterhorn-Blitz 218 m, Swiss Bob Run 245 m, Eurosat 292 m | 0,90 |
| blue fire | WODAN 456 m, Atlantica 649 m, Voltron 854 m | 0,07 |

Matterhorn-Blitz est au milieu d'un groupe de grosses attractions, donc un fan de sensations
qui sort de Swiss Bob Run ou d'Eurosat y passe souvent. Voltron est un peu plus au bord de
ce groupe, et blue fire est carrément isolé (d'où sa petite barre, alors que c'est une des
plus grosses attentes du parc). C'est la même limite que dans la partie 2 : le modèle ne
connaît pas la « vraie » attractivité de chaque attraction, seulement sa catégorie et sa
position.

**L'effet des entrées.** Europa-Park a **deux entrées** : l'entrée principale (au nord, aux
caisses à côté de la gare EP-Express « Alexanderplatz »), et l'entrée des hôtels, dans le
quartier espagnol (au sud, juste au nord de l'hôtel Castillo Alcazar, à 845 m à pied). L'entrée des hôtels n'est utilisée **que par les
clients des hôtels du parc**, donc par une petite partie des visiteurs. Je ne connais pas
cette part : je prends 10 % comme hypothèse de référence, et je la fais varier de 0 à 30 %.
Les visiteurs « réapparaissent » aux entrées (vecteur de personnalisation) au lieu de
n'importe où.

Mon export OpenStreetMap ne contient pas les portes d'entrée. J'ai donc pointé **les deux
entrées moi-même sur une carte**. Pour l'entrée principale, j'ai relevé ses coordonnées sur
openstreetmap.org. Pour l'entrée des hôtels, j'ai calé la carte sur 4 attractions connues
(écart de 2 à 4 m après calage).

| Part par l'entrée des hôtels | Masse des 5 attractions près de l'entrée principale | Masse des 5 près de l'entrée des hôtels | ρ avec l'attente |
|---|---|---|---|
| (sans entrée : uniforme) | 10,4 % | 10,0 % | +0,49 (p = 0,002) |
| 0 % (une seule entrée) | 27,7 % | 3,8 % | +0,12 (p = 0,48) |
| 5 % | 26,6 % | 5,2 % | +0,11 (p = 0,50) |
| **10 % (référence)** | **25,5 %** | **6,7 %** | **+0,17 (p = 0,31)** |
| 20 % | 23,2 % | 9,6 % | +0,23 (p = 0,16) |
| 30 % | 20,9 % | 12,5 % | +0,28 (p = 0,09) |

![entrées](figures/3_entrees.png)

Les 5 attractions près de l'entrée principale sont Castello dei Medici, Volo da Vinci,
Jim Knopf, Euro-Tower et Madame Freudenreich. Près de l'entrée des hôtels : Kolumbusjolle,
Glückspilz, Alpenexpress Enzian, Tiroler Wildwasserbahn et la grande roue. Dans les deux
cas, ce sont des attractions calmes, familiales ou pour enfants, où on attend peu.

Ce que j'en retiens :

- **Les entrées comptent beaucoup** : avec une seule entrée, les 5 attractions voisines
  passent de 10,4 % à 27,7 % de la masse. La partie 5 montre que les visiteurs n'oublient
  jamais vraiment par où ils sont entrés.
- **Une seule entrée, c'est le pire modèle** pour prédire les attentes (ρ = +0,12) : il
  envoie beaucoup de monde vers des attractions calmes, juste parce qu'elles sont près de
  l'entrée.
- **Avec ma part de référence (10 %, qui reste une hypothèse), l'entrée des hôtels ne change
  presque rien** (+0,17, pas significatif). Même à 30 %, l'effet reste faible (+0,28,
  p = 0,09), et on reste loin du modèle uniforme (+0,49). Je ne choisis pas la part qui
  donne la meilleure corrélation : ce serait régler le modèle pour coller aux données, comme
  pour s dans la partie 8.
- **La position exacte compte.** Dans une première version, les entrées étaient au centre
  des zones Deutschland et Spanien d'OpenStreetMap. L'entrée des hôtels était seulement 69 m
  plus loin, mais les 5 attractions voisines n'étaient plus les mêmes (Atlantica et WODAN au
  lieu de Glückspilz et Alpenexpress), et le ρ à 10 % valait +0,24 au lieu de +0,17. Pour
  l'entrée principale (145 m d'écart), le ρ avec une seule entrée est passé de +0,16 à
  +0,12. Le modèle de gravité est très sensible à la position des points de départ, à cause
  de la portée de 150 m.
- Comme ces visiteurs sont des clients des hôtels, ils ne ressemblent sûrement pas au
  visiteur moyen (souvent plusieurs jours, souvent en famille ?). Mon modèle leur donne les
  mêmes goûts que les autres : c'est une limite.

### 4. Une attraction tombe en panne

Je ferme Voltron Nevera (la plus grosse attente : 37 min) et je regarde où va la foule.

| Attraction | Variation de π | Distance à Voltron |
|---|---|---|
| WODAN | +8,1 % | 705 m |
| Whale Adventures | +8,0 % | 710 m |
| ... | | |
| Matterhorn-Blitz | +2,1 % | 218 m |
| Cassandra's Curse | −2,5 % | 198 m |
| Euro-Mir | −4,1 % | 297 m |
| Atlantis Adventure | **−5,3 %** | 122 m |

Corrélation entre le gain et la distance à Voltron : **ρ = +0,90**.

![panne](figures/4_panne.png)

**C'est le contraire de ce que j'imaginais.** Je pensais que la foule irait chez les
voisines. En fait, les voisines **perdent** du monde, et ce sont les attractions les plus
loin qui gagnent. L'explication : avant la panne, 28 % des visiteurs qui sortaient de
Voltron allaient vers ses 3 voisines. Sans Voltron, ce flux disparaît, et la probabilité se
répartit sur tout le reste du parc.

**Limite importante** : la chaîne de Markov n'a pas de mémoire. Elle ne sait pas que des
gens étaient **déjà devant Voltron** au moment de la panne. Dans la réalité, ces gens-là
iraient sûrement à côté. Mon modèle décrit ce qui se passe **après** que les visiteurs ont
appris la panne, pas le moment de la panne.

**Le puits** (comme l'exercice 2.2 du TP2) : si on bloque la sortie de Voltron (ligne de P
nulle), la masse de probabilité fuit. Elle vaut 0,97 après 1 pas, 0,59 après 10, et 0,19
après 30. PageRank règle ça en renvoyant la masse perdue vers le vecteur de personnalisation.

**Ce que veut dire l'amortissement d.** Je vois le parc comme une chaîne « absorbante » : à
chaque attraction, le visiteur part du parc avec la probabilité 1 − d. Le nombre moyen de
visites de chaque attraction est donné par la matrice N = (I − dP)⁻¹. J'ai vérifié deux
choses :

- le nombre moyen d'attractions faites vaut 6,667 = 1/(1 − d) ;
- le PageRank personnalisé depuis les entrées (90 % principale, 10 % hôtels) vaut exactement
  (1 − d) × le nombre moyen de visites, à 10⁻¹³ près.

Le visiteur n'a pas le même parcours selon son entrée. Venu par l'entrée principale, il fait
le plus souvent Castello dei Medici (1,09 fois), Matterhorn-Blitz et Swiss Bob Run (0,5 fois).
Venu par l'entrée des hôtels : Kolumbusjolle (1,11 fois), Glückspilz (0,42) et Alpenexpress
Enzian (0,34). Le « plus de 1 fois » vient de mon modèle : je fais commencer le visiteur **sur**
l'attraction la plus proche de l'entrée, donc elle compte toujours comme une visite.

Donc **d = 0,85, ça veut dire « un visiteur fait en moyenne 6,7 attractions »**. Pour un
vrai visiteur d'Europa-Park, qui fait plutôt une dizaine d'attractions dans la journée
(chiffre à vérifier), il faudrait prendre d ≈ 0,9. Le d de Brin et Page n'est pas une
constante magique, il a un sens concret ici.

### 5. En combien de pas un visiteur oublie-t-il par où il est entré ?

| Graphe | λ₂ | Temps pour oublier l'entrée |
|---|---|---|
| Attractions, départ par l'entrée principale | 0,795 | 16 attractions pour être à moins de 1 % de la loi stationnaire |
| Attractions, départ par l'entrée des hôtels | 0,795 | 19 attractions |
| Attractions, départ par les deux entrées (10 % hôtels) | 0,795 | 15 attractions |
| Chemins (marche au hasard paresseuse) | 0,999972 | environ 36 000 pas, soit **114 km** de marche |

![mélange](figures/5_melange.png)

Sur le graphe des attractions, la distance à la loi stationnaire diminue exactement comme
|λ₂|ⁿ : la pente mesurée est ×0,7948 par pas, comme |λ₂| = 0,7948. C'est la puissance
itérée du TP1, vue autrement : la 2ᵉ valeur propre décide de la vitesse.

λ₂ ne dépend pas du point de départ : les trois courbes ont la même pente. Le départ ne
change que le **point de départ de la droite**. L'entrée des hôtels est au bord du parc, donc
plus loin de « l'équilibre », et il faut 19 attractions au lieu de 16. Partir des deux
entrées à la fois aide un peu (15) : le mélange de départ ressemble déjà plus à la loi
stationnaire.

**Ce qui est intéressant, c'est de comparer à la vraie vie** : il faut 16 attractions pour
oublier l'entrée, mais un visiteur n'en fait qu'environ 7 (partie 4). **Un vrai visiteur
n'oublie donc jamais par où il est entré.** La loi stationnaire, que PageRank calcule, ne
décrit pas vraiment une journée de visite. Elle décrit un visiteur qui resterait dans le
parc pour toujours. Ça explique aussi pourquoi l'entrée comptait autant dans la partie 3.

Sur le réseau de chemins, c'est encore pire : il faudrait marcher 114 km au hasard pour
oublier l'entrée. Une marche au hasard sur les chemins est donc un très mauvais modèle de
visiteur, qui lui sait où il va.

### 6. Puissance itérée ou système linéaire ?

PageRank, c'est aussi la solution d'un système linéaire : (I − dPᵀ) π = (1 − d) v.

**Attention, le tableau mélange deux graphes** : les itérations et les temps sont mesurés sur
le **réseau de chemins** (3 328 points, là où la taille compte), et le conditionnement κ₁ est
calculé sur le **graphe des attractions** (38 points, matrice pleine, donc `np.linalg.cond`
est possible).

| d | Itérations (chemins) | Prévu par log(tol)/log(d) | Puissance itérée (chemins) | spsolve (chemins) | κ₁(I − dPᵀ) (attractions) | (1+d)/(1−d) |
|---|---|---|---|---|---|---|
| 0,5 | 29 | 33 | 0,002 s | 0,009 s | 3,0 | 3,0 |
| 0,85 | 117 | 142 | 0,008 s | 0,003 s | 12,3 | 12,3 |
| 0,99 | 1 622 | 2 291 | 0,11 s | 0,003 s | 199 | 199 |
| 0,999 | 14 265 | 23 014 | 1,0 s | 0,003 s | 1 999 | 1 999 |

![amortissement](figures/6_amortissement.png)

- Le nombre d'itérations grandit comme 1/(1 − d). Il est un peu en dessous de la prévision,
  parce que la vraie vitesse est d × |λ₂| et pas seulement d.
- Le conditionnement vaut **exactement** (1 + d)/(1 − d). Au début j'ai cru que c'était un
  hasard, mais ça se démontre. Les colonnes de Pᵀ somment à 1 et la diagonale est nulle,
  donc ‖I − dPᵀ‖₁ = 1 + d pile. Et (I − dPᵀ)⁻¹ = Σ dᵏ(Pᵀ)ᵏ a des colonnes qui somment à
  1/(1 − d). Quand d tend vers 1, le problème devient mal conditionné, comme la matrice de
  Hilbert.
- **Sur ce parc, le solveur direct gagne** dès d = 0,85, et il est 300 fois plus rapide à
  d = 0,999. Ce n'est pas une contradiction avec Google : avec 3 328 points creux, la
  résolution directe est facile. Avec des milliards de pages, elle est impossible, et la
  puissance itérée redevient la seule option. **Le bon choix dépend de la taille.**

### 7. Arbre couvrant minimal : quels chemins sont indispensables ?

| | Résultat |
|---|---|
| Kruskal (le mien) | 18 008,609 m, 7 ms |
| Prim (le mien) | 18 008,609 m, 18 ms, exactement les mêmes arêtes |
| networkx | 18 008,609 m |
| Longueur gardée | 79 % (22,8 km → 18,0 km) |
| Ponts (chemins sans alternative) | 491 sur 3 601 |
| Trajets entre attractions avec l'arbre seul | 1,85 fois plus longs en moyenne |
| Pire cas | Euro-Tower → Madame Freudenreich : 152 m deviennent 1 015 m (×6,7) |

![arbre](figures/7_arbre.png)

Seulement 21 % de la longueur des chemins sert à faire des boucles. Le reste est
indispensable pour que tout reste relié. Mais ces 21 % de « raccourcis » comptent beaucoup
pour les visiteurs : sans eux, on marche 1,85 fois plus. **L'arbre couvrant minimal
minimise la longueur de chemins à construire, pas la longueur à marcher**, et ce ne sont pas
du tout les mêmes objectifs. C'est un bon exemple d'un algorithme qui répond exactement à sa
question, mais pas forcément à la nôtre.

Il y a 491 ponts (3,1 km), c'est-à-dire des chemins qui sont dans **tous** les arbres
couvrants. J'ai vérifié que 397 d'entre eux (81 %) mènent à des culs-de-sac : derrière eux,
il n'y a aucune boucle.

**Temps de calcul** sur des graphes aléatoires plans jusqu'à 100 000 points : les trois
méthodes ont une pente log-log entre 1,05 et 1,25 (ça bouge un peu d'un lancement à
l'autre, ce sont des temps mesurés), donc presque linéaire. C'est cohérent
avec O(m log m) pour Kruskal et O(m log n) pour Prim, car le log ajoute juste un peu de
pente. Mon Kruskal est plus rapide que networkx parce que je trie avec numpy, alors que la
boucle union-find reste en Python.

### 8. Et si on tient compte du débit ?

**L'idée.** Une file d'attente se forme quand il arrive plus de monde que l'attraction ne peut
en faire passer. Pour l'attraction i :

- la demande, c'est λᵢ = N × πᵢ personnes par heure (N = nombre de tours demandés par heure
  dans tout le parc, πᵢ = mon PageRank) ;
- le débit, c'est μᵢ personnes par heure ;
- le taux d'occupation, c'est ρᵢ = λᵢ / μᵢ.

Avec le modèle de file le plus simple (M/M/1), l'attente moyenne vaut 1 / (μᵢ − λᵢ) : elle
explose quand ρᵢ s'approche de 1 (graphique de gauche). Je ne connais pas N, mais pour un
**classement** je n'en ai pas besoin : ρᵢ est proportionnel à πᵢ / μᵢ. Donc si le modèle est
bon, πᵢ / μᵢ devrait mieux coller aux attentes que πᵢ tout seul.

**Les données.** Le parc ne publie pas de liste officielle des débits. J'ai pris les débits
théoriques sur [freizeitpark-welt.de](https://www.freizeitpark-welt.de/freizeitparks/europa_park/attraktionen)
(une fiche par attraction) et, pour ARTHUR qui n'y est pas, sur Wikipédia en allemand.
J'ai trouvé **34 attractions sur 38** (il manque la grande roue Bellevue, Arena of Football,
Josefinas Zauberreise et Whale Adventures, que je laisse vides au lieu d'inventer). La source
de chaque chiffre est dans `donnees/debits_theoriques.csv`. Les deux sites ne sont pas
toujours d'accord (blue fire : 1720 ou 1450 ; Euro-Mir : 1880 ou 1600), donc je garde les
deux colonnes.

**Résultat : le débit fait baisser la corrélation au lieu de l'augmenter.**

| Ce que je compare à l'attente (34 attractions) | ρ de Spearman | p-value |
|---|---|---|
| catégorie seule | +0,81 | < 0,001 |
| catégorie / débit | +0,27 | 0,13 |
| plan + catégorie (π) | +0,52 | 0,002 |
| plan + catégorie / débit (π / μ) | **0,00** | 1,00 |
| débit seul (1 / μ) | −0,50 | 0,003 |

![débit](figures/8_debit.png)

**Pourquoi ?** Le dernier chiffre donne la réponse : **plus une attraction a de débit, plus
on y attend** (ρ = +0,50 entre μ et l'attente). Ça paraît à l'envers, mais c'est logique : le
parc **construit des attractions à gros débit là où il sait qu'il y aura du monde**.

| Catégorie | Nombre | Débit moyen | Attente moyenne |
|---|---|---|---|
| sensations | 10 | 1475 p/h | 21,8 min |
| famille | 12 | 1161 p/h | 9,8 min |
| enfants | 8 | 558 p/h | 3,1 min |
| calme | 4 | 1268 p/h | 3,0 min |

Une grosse montagne russe a un débit environ 3 fois plus gros qu'un manège pour enfants, et
pourtant on y attend 7 fois plus longtemps. Ça veut dire que sa vraie demande est **beaucoup
plus** que 3 fois plus forte. Or dans mon modèle, une attraction « sensations » n'attire que
4 fois plus qu'une attraction « enfants ». Ma demande est donc beaucoup trop « plate », et
quand je divise par le débit, je pénalise justement les attractions les plus populaires.

Pour le vérifier, je fais varier deux choses : s (combien de fois une « sensations » attire
plus qu'une « enfants ») et β (je divise par μ^β : β = 0 ignore le débit, β = 1 est le
modèle complet).

| β | s = 4 | s = 10 | s = 30 | s = 100 |
|---|---|---|---|---|
| 0 | +0,52 | +0,62 | +0,65 | +0,63 |
| 0,5 | +0,27 | +0,41 | +0,51 | +0,47 |
| 1 | 0,00 | +0,29 | +0,42 | +0,45 |

Plus la demande des « sensations » est forte, moins diviser par le débit fait de dégâts, ce
qui confirme l'explication. Mais **dans aucun cas** le débit n'améliore le résultat. Ce
tableau sert à comprendre, pas à choisir le meilleur s : avec 34 attractions, régler s pour
coller aux attentes serait de la triche.

**Le seul endroit où le débit va dans le bon sens** : parmi les 10 « sensations », celles qui
ont un plus petit débit ont un peu plus d'attente (ρ = +0,13). C'est le signe attendu, mais
sur 10 attractions ce n'est pas significatif.

**Goulot d'étranglement.** Si la demande totale N augmente, l'attraction i sature quand
N πᵢ = μᵢ, donc la première à saturer est celle qui a le plus petit μᵢ / πᵢ. Dans mon modèle,
c'est Volo da Vinci (450 p/h) puis Matterhorn-Blitz (960 p/h), vers N ≈ 14 000 tours par
heure. Pour Matterhorn-Blitz ça colle (20 min d'attente, beaucoup pour son débit). Mais
juste après vient Tower Tow, qui a 1 minute d'attente en vrai : mon modèle lui donne trop
de visiteurs parce qu'il est entouré d'autres attractions (ici, les visiteurs partent de
n'importe où : l'entrée ne joue pas).

**Ce que j'en retiens** : le débit est important, mais on ne peut pas juste diviser une
demande approximative par le débit. Il faudrait connaître la **vraie** demande de chaque
attraction (par exemple avec des comptages de visiteurs), et le parc a déjà adapté les débits
à cette demande. Le débit ne sert donc pas à **deviner** les attentes, il sert à
**expliquer** les écarts une fois qu'on connaît la demande.

---

## Ce que je retiens

1. **Le plan seul ne prédit pas les attentes**, et il est même légèrement à l'envers : les
   attractions les plus attendues sont au bord du parc. Ce qui compte, c'est le type
   d'attraction, pas sa position.
2. **La marche au hasard sur les chemins mesure le dessin de la carte**, pas la géographie
   (π = degré / 2m, et le degré dépend du nombre de points mis dans les virages).
3. **Le d de PageRank a un sens concret** : 1/(1 − d) attractions par visiteur.
4. **Les entrées comptent** : une seule entrée donne le pire modèle (ρ = +0,12). L'entrée des
   hôtels, réservée aux clients des hôtels, ne change presque rien à 10 %, et le
   résultat est très sensible à sa position exacte.
5. **La loi stationnaire décrit un visiteur éternel** : un vrai visiteur fait environ 7
   attractions, il en faudrait 16 pour oublier l'entrée.
6. **Une panne vide le quartier** dans ce modèle, au lieu de le remplir, parce que la chaîne
   n'a pas de mémoire.
7. **Diviser par le débit n'aide pas**, parce que le parc donne déjà un gros débit aux
   attractions populaires. Il faudrait connaître la vraie demande pour que le débit serve.

## Limites (ce que je n'ai pas pu faire ou pas vérifié)

- **Les débits sont théoriques et viennent de sites de fans**, pas du parc. En vrai, des
  places restent vides (surtout sur les attractions aquatiques), et il en manque 4 sur 38.
- **Les attentes Queue-Times sont des moyennes sur toutes les années**, été et hiver
  mélangés. Voltron (ouverte en 2024) n'a pas le même historique que Silver Star (2002).
- **Les catégories et l'attractivité sont des choix.** Les catégories ont été proposées avec
  l'IA, et j'en ai changé certaines moi-même. Un autre choix donnerait
  d'autres chiffres. Je n'ai pas essayé de les « régler » pour coller aux attentes, ce qui
  serait de la triche avec seulement 38 attractions.
- **La portée de 150 m** n'est pas mesurée, et le tableau de la partie 2 montre que le
  résultat en dépend.
- **Les deux entrées** ont été pointées à la main sur une carte (précision de quelques
  mètres). La partie 3 montre que quelques dizaines de mètres changent déjà les résultats.
- **La part de visiteurs par l'entrée des hôtels (10 %)** est une hypothèse. Il faudrait la
  calculer avec le nombre de chambres des hôtels du parc, leur taux de remplissage et la
  fréquentation du parc. Je montre l'effet de 0 à 30 %. Les clients des hôtels ont aussi les
  mêmes goûts que les autres dans mon modèle, ce qui est sûrement faux.
- **38 attractions, c'est peu** : beaucoup de corrélations ne sont pas significatives, et je
  l'indique à chaque fois.
- **À faire ensuite** : simplifier le graphe des chemins (fusionner les points de degré 2)
  pour que la marche ne dépende plus du dessin, estimer la vraie demande de chaque attraction, et utiliser l'historique
  heure par heure pour tester le modèle à différents moments de la journée.

## Sources et licences

- Chemins et positions : © les contributeurs OpenStreetMap, licence ODbL (requête Overpass
  dans `donnees/requete_overpass.txt`, téléchargée le 8 décembre 2026).
- Temps d'attente moyens : Powered by [Queue-Times.com](https://queue-times.com/parks/51/stats),
  page de statistiques consultée le 8 décembre 2026.
- Débits théoriques : [freizeitpark-welt.de](https://www.freizeitpark-welt.de/freizeitparks/europa_park/attraktionen)
  et [Wikipédia en allemand](https://de.wikipedia.org/wiki/Europa-Park) (CC BY-SA), consultés
  le 8 décembre 2026. Le lien exact pour chaque attraction est dans `donnees/debits_theoriques.csv`.

## Utilisation de l'IA

J'ai utilisé **Claude Code** (Anthropic) tout au long du projet. Je préfère dire clairement
qui a fait quoi.

**Ce que l'IA a fait**

- Elle a écrit la plus grande partie du code (`donnees.py`, `markov.py`, `arbres.py`,
  `experiences.py`) et une première version de ce README.
- Elle a fait une relecture par rapport aux consignes d'évaluation du module. Cette relecture
  a trouvé et corrigé :
  - un bug sous Windows : les fichiers n'étaient pas lus en UTF-8, donc 5 attractions avec
    des accents n'étaient pas reconnues (33 au lieu de 38), et le script plantait en
    affichant π ;
  - les chemins des figures (le script ne marchait que depuis le dossier `projet/`) ;
  - une erreur dans ce README (10 attractions « sensations », pas 12) et une valeur qui ne
    correspondait pas à ce que le code affiche (+0,81, pas +0,84) ;
  - il manquait les p-values, que j'ai fait ajouter.

**Ce que j'ai fait moi-même**

- **J'ai fait vérifier mon dépôt par rapport à la grille d'évaluation**, puis j'ai demandé
  de corriger ce qui n'allait pas.
- **J'ai remarqué que le modèle n'avait qu'une seule entrée.** Europa-Park en a deux :
  l'entrée principale et l'entrée des hôtels, dans le quartier espagnol. J'ai précisé que
  cette entrée n'est utilisée **que par les clients des hôtels du parc**, donc par peu de
  visiteurs. C'est ce qui a donné la partie « effet des entrées » (partie 3).
- **J'ai pointé moi-même la position exacte des deux entrées sur une carte** : l'entrée des
  hôtels (au nord de l'hôtel Castillo Alcazar) et l'entrée principale (les caisses à côté
  de la gare EP-Express). La première version les plaçait au centre des zones Spanien et
  Deutschland d'OpenStreetMap. Avec mes positions, les résultats ont changé, ce qui montre
  que le modèle est très sensible aux points de départ.
- **J'ai fait à la main la correspondance entre les noms d'attractions** anglais
  (Queue-Times) et allemands (OpenStreetMap), par exemple « Swiss Bob Run » =
  « Schweizer Bobbahn ».
- **Les catégories des attractions** (sensations, famille, enfants, calme) ont été proposées
  avec l'IA, et **j'en ai changé certaines moi-même**.
- **J'ai demandé si le modèle tenait compte des horaires d'ouverture** et du temps passé à
  attendre. Ce n'est pas le cas : le « 7 attractions par visiteur » vient du réglage de d,
  pas d'une vraie journée. Je l'ai gardé comme limite plutôt que d'ajouter un « budget
  temps » avec des durées de tours que je n'ai pas.

**Ce que je n'ai pas vérifié moi-même**

- Je n'ai pas vérifié à la main les débits trouvés sur les sites de fans.
