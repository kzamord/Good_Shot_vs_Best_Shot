# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "La défense dans l'équation : où sera la défense quand le ballon arrivera ?",
    "objectif": """
Pour noter une passe, il ne suffit pas de regarder où sont les défenseurs **au moment de la passe** : pendant le vol du
ballon et le temps de réception, ils se replacent. Ce notebook construit et **valide** un modèle simple de ce
replacement, le **modèle cinématique** :

- chaque défenseur garde d'abord son élan pendant un temps de réaction ;
- puis le premier qui peut arriver court vers le receveur à vitesse maximale, jusqu'à une distance plancher.

Le modèle est calibré sur de **vraies passes suivies d'un catch-and-shoot**, pour lesquelles on connaît la vraie distance
du défenseur au moment du tir. On le compare à une défense immobile et à l'ancienne hypothèse du notebook 02.
""",
    "entrees": [
        "Les passes réussies qui mènent à un tir (`passes`) et les tirs catch-and-shoot.",
        "Le tracking au moment de chaque passe (mis en cache dans `cache/pass_frames3.parquet`).",
        "Le modèle de réussite `models/xfg_portable.joblib` (notebook 01).",
    ],
    "sorties": [
        "Les paramètres du modèle cinématique (repris dans `arrival.PARAMS`, utilisés par les notebooks 02, 05, 09, 10).",
        "Un tableau de validation et trois figures (prédit vs réel, calibration des options, exemple sur le terrain).",
    ],
    "retenir": [
        "555 passes suivies d'un catch-and-shoot en moins de 3 s servent de test.",
        "Paramètres retenus : réaction 0,5 s, vitesse max 11 ft/s, distance plancher 4 ft, le receveur garde son élan (×1).",
        "Erreur moyenne sur la distance du défenseur au tir : 1,83 ft avec le modèle cinématique, contre 2,06 ft avec l'ancienne hypothèse.",
        "La valeur d'option prédite au moment de la passe suit mieux la qualité du tir réellement obtenu : corrélation 0,59 contre 0,46.",
        "Les paramètres sont choisis « match laissé de côté » : le modèle n'est jamais testé sur un match qui a servi à le régler.",
    ],
    "notions": [
        ("Modèle cinématique", "un modèle physique simple : position + vitesse + temps de réaction + vitesse max, sans apprentissage automatique."),
        ("Recherche sur grille", "on essaie toutes les combinaisons de paramètres d'une liste (ici 4 × 5 × 3 × 3 = 180) et on garde celle qui fait la plus petite erreur."),
        ("MAE (erreur absolue moyenne)", "la moyenne des écarts, en valeur absolue, entre prédit et réel ; ici en pieds (ft)."),
        ("Tableau numpy à 3 dimensions", "D a la forme (passes, 5 défenseurs, 2 coordonnées) : on calcule tout d'un coup au lieu de faire des boucles."),
    ],
    "cellules": {
        1: """
Imports et réglages. `itertools.product` servira à fabriquer toutes les combinaisons de paramètres. La vitesse de passe
(51,3 ft/s) et le temps de réception (0,8 s) viennent des calibrations du notebook 02.
""",
        2: """
**L'échantillon de test.** On garde les passes réussies qui mènent à un tir, on retrouve le tir du receveur dans la même
chance (`merge` sur la chance et le joueur), on garde le premier tir après la passe, puis seulement les catch-and-shoot
pris dans les 3 s avec un shotQuality et une distance de défenseur connus. Chaque passe devient un « instant de
décision » du passeur (`pseudo`) : on lit le tracking à ce moment-là (`frames_for`) et on place tous les joueurs
(`release_positions`).
""",
        3: """
**Calibrer le modèle, sans tricher.**
1) `kin` donne la position et la vitesse de chaque joueur au moment de la passe ; on prend le receveur et les 5 défenseurs.
2) On range les défenseurs dans des tableaux numpy `D` (positions) et `Dv` (vitesses) de forme (passes, 5, 2).
3) `T` = durée de vol + temps de réception ; `truth` = la vraie distance du défenseur le plus proche au tir.
4) `predict` calcule la distance prédite pour un jeu de paramètres (réaction, vitesse max, plancher, avance du receveur).
5) Pour chaque match, on choisit sur les 9 autres matchs les paramètres qui minimisent l'erreur, et on prédit le match
   laissé de côté (`logo`). On affiche aussi les paramètres choisis sur tous les matchs.
""",
        4: """
**Le bilan.** On compare trois prédictions de la distance au tir : une défense immobile (la distance au moment de la
passe), l'ancienne hypothèse du notebook 02 (le défenseur le plus proche ferme à 7 ft/s, plancher 3,6 ft) et le modèle
cinématique. La fonction `bilan` calcule l'erreur moyenne, la corrélation et le biais (prédit − réel).
""",
        5: """
Deux nuages de points prédit vs réel (ancienne hypothèse et modèle cinématique), avec la moyenne par tranche (ligne
noire). Un modèle parfait suivrait la diagonale pointillée.
""",
        6: """
**Le test qui compte : la valeur de l'option.** Ce qui nous intéresse au final, c'est la valeur de la passe. On calcule
l'option du receveur avec l'ancienne hypothèse (`apply_pass_delay`) et avec le modèle cinématique (`apply_kinematic`),
on prédit son xFG, puis on compare au shotQuality du tir réellement obtenu : corrélation, moyennes et réussite réelle.
""",
        7: """
**Calibration des options** : on découpe les options en 6 groupes selon la valeur prédite et on trace la qualité
moyenne du tir réellement obtenu. Si la courbe suit la diagonale, les options prédites « tiennent leurs promesses ».
""",
        8: """
**Un exemple sur le terrain.** On choisit une passe où le défenseur a beaucoup fermé (la défense immobile se tromperait de
plus de 3 ft) avec une erreur de prédiction typique (la médiane). On dessine les joueurs au moment de la passe (pleins)
et au moment du tir (vides), le receveur entouré, et une flèche du défenseur vers sa position prédite (×) par le modèle.
""",
    },
    "fonctions_locales": {
        "kin": "Position et vitesse de chaque joueur d'un rôle donné au moment de la passe (fonction anonyme autour de options._player_kinematics).",
        "predict": "Distance prédite du défenseur le plus proche au receveur, au moment du tir, pour un jeu de paramètres.",
        "mae": "Erreur absolue moyenne entre deux séries, en ignorant les valeurs manquantes.",
        "bilan": "Erreur moyenne, corrélation et biais d'une prédiction de distance.",
    },
    "exercices": [
        "Dans la cellule 3, élargis la grille (`[0.1, 0.3, 0.5, 0.7, 0.9]` pour la réaction) : les paramètres retenus changent-ils ?",
        "Fixe `vmax = 15` à la main dans `predict` et regarde l'erreur : une défense plus rapide colle-t-elle mieux à la réalité ?",
        "Dans la cellule 2, passe le délai maximal de 3 s à 2 s : combien de passes restent, et l'erreur change-t-elle ?",
        "Dans la cellule 8, remplace `len(cand_i) // 2` par 0 pour voir l'exemple le mieux prédit, puis par -1 pour le pire.",
    ],
}
