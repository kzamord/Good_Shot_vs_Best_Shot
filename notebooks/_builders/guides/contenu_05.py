# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "La défense jugée sur toutes les options (point C)",
    "objectif": """
C'est le **point C** auquel tu tenais : juger la défense non pas sur le tir pris, mais sur **toutes les options** qu'elle
laisse à l'attaque. L'idée :

1. On mesure la **place normale** d'un défenseur (où il se tient habituellement selon la position de son joueur et du ballon).
2. Quand un défenseur a quitté sa place normale (une **aide**), on recalcule la meilleure option de l'attaque dans deux
   scènes : la réalité, et « s'il était resté à sa place ».
3. La **valeur de l'aide** = ce que la défense a gagné en points d'options retirés à l'attaque. Positive : bonne aide ;
   négative : l'aide a ouvert quelque chose de mieux ailleurs.

On regarde ensuite deux exemples sur le terrain, puis les joueurs et les équipes, en vérifiant si ces classements sont fiables.
""",
    "entrees": [
        "Les tirs, le tracking aux tirs, la réussite saison, les effectifs.",
        "Les modèles `xfg_portable.joblib`, `foul.joblib` (notebook 01) et `turnover.joblib` (notebook 08).",
        "Les matchups SkillCorner (qui défend sur qui), via `defense.assignments`.",
    ],
    "sorties": [
        "Figures : `figures/08_bonne_aide.png`, `09_mauvaise_aide.png`, `10_valeur_des_aides.png`.",
        "Tableaux : bilan des aides, classement des joueurs, résumé par équipe.",
    ],
    "retenir": [
        "La moitié des défenseurs sont à au moins 4 ft de leur place normale au moment du tir : c'est le seuil retenu pour parler d'aide.",
        "Sur 2 772 aides sans ballon, 79 % sont neutres (elles ne changent pas la meilleure option), 12 % bonnes, 9 % mauvaises.",
        "Quand le défenseur du tireur s'écarte de sa distance normale de contestation, c'est mauvais 6 fois sur 10.",
        "Le classement des joueurs n'est PAS fiable sur 10 matchs : la moyenne d'une moitié de leurs aides ne prédit pas l'autre moitié (corrélation −0,26). Il faut le dire clairement.",
    ],
    "notions": [
        ("Place normale", "la position médiane d'un défenseur, mesurée sur les données : plus son joueur est loin du ballon, plus il « lâche » vers le panier (côté aide)."),
        ("Contrefactuel", "la scène « et si… » : on remet le défenseur à sa place normale et on recalcule les options, tout le reste étant identique."),
        ("Matchup", "l'attaquant dont un défenseur a la charge, selon SkillCorner."),
        ("Test de stabilité (split-half)", "on coupe les données d'un joueur en deux moitiés : si la moyenne d'une moitié prédit celle de l'autre, le classement mesure quelque chose de réel ; sinon, c'est du bruit."),
    ],
    "cellules": {
        1: """
Imports et chargement de tout ce qu'il faut : tirs, tracking aux tirs, positions de tous les joueurs, réussite saison,
modèles de réussite et de fautes, effectifs (avec les identifiants de joueurs fusionnés). `MIN_DEV = 4` ft : un
défenseur à plus de 4 ft de sa place normale est considéré comme en aide.
""",
        2: """
**La place normale.** `assignments` dit qui défend sur qui à chaque tir ; `normal_spot_curve` mesure où se placent
habituellement les défenseurs sans ballon (le décalage vers le panier selon la distance de leur joueur au ballon) et la
distance normale de contestation sur le tireur ; `normal_spots` calcule pour chaque défenseur sa place normale et son
écart (`deviation`). Le graphique montre le nuage des défenseurs et la courbe médiane.
""",
        3: """
**La valeur de chaque aide.** `help_values` fait le calcul contrefactuel pour chaque défenseur à plus de 4 ft de sa
place : meilleure option de l'attaque dans la réalité et s'il était resté à sa place, risque de perte et lancers
francs compris. On ajoute le type (contestation du tireur ou aide sans ballon), le nom, l'équipe, le match. Le tableau
classe les aides en bonnes (> +0,05 pt), neutres et mauvaises (< −0,05 pt).
""",
        4: """
**Deux scènes côte à côte.** Trois fonctions :
- `scene_values` recalcule toutes les options d'un tir, éventuellement en déplaçant un défenseur à une autre place ;
- `draw_scene` dessine une scène : défenseurs en bulles violettes avec leur numéro de maillot, défenseur qui aide entouré d'un anneau orange, attaquants en ronds colorés par la valeur de leur option (rouge = faible, bleu = forte), meilleure option en gras ;
- `compare` met côte à côte la réalité et « s'il était resté à sa place », avec une légende sous les deux terrains.
On choisit la meilleure et la pire aide parmi les tirs où les 10 joueurs sont vus par la caméra, et on enregistre les deux figures.
""",
        5: """
**Qui aide bien ?** Par joueur (au moins 25 aides) : nombre d'aides, somme et moyenne des valeurs, bonnes et mauvaises
aides. Le graphique en barres classe les joueurs par somme (bleu si positive, rouge si négative).
""",
        6: """
**Le test de stabilité.** Chaque équipe ne joue qu'1 ou 2 des 10 matchs ; on coupe donc les aides de chaque joueur en
deux moitiés (une sur deux, dans l'ordre du temps). On calcule la moyenne de chaque moitié, puis la corrélation entre
les deux moitiés sur les joueurs qui ont au moins 10 aides dans chacune. Résultat proche de 0 : le classement est
encore dominé par le hasard.
""",
        7: """
Le résumé par équipe et par type d'action défensive : nombre, moyenne et somme des valeurs, triés par la somme des aides sans ballon.
""",
    },
    "fonctions_locales": {
        "scene_values": "Recalcule toutes les options d'un tir, éventuellement après avoir déplacé un défenseur à sa place normale.",
        "draw_scene": "Dessine une scène : défenseurs, attaquants colorés par la valeur de leur option, flèche de déplacement.",
        "compare": "Met côte à côte la scène réelle et la scène « s'il était resté à sa place », avec la valeur de l'aide.",
    },
    "exercices": [
        "Change `MIN_DEV` (cellule 1) à 3 puis 6 ft : combien d'aides restent, et la répartition bonnes / neutres / mauvaises change-t-elle ?",
        "Change `SEUIL = 0.05` en 0.1 (cellule 3) : la part d'aides neutres augmente-t-elle beaucoup ?",
        "Dans la cellule 4, remplace `.iloc[0]` par `.iloc[1]` pour voir la deuxième meilleure et la deuxième pire aide.",
        "Refais le test de stabilité (cellule 6) en coupant par match plutôt qu'une aide sur deux : que se passe-t-il ?",
    ],
}
