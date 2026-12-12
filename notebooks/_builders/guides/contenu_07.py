# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Tactiques : défense individuelle ou de zone, et quelle attaque marche contre quelle défense",
    "objectif": """
Ce notebook a une histoire en plusieurs étapes, et c'est ce qui le rend intéressant : on a **essayé, mesuré, échoué, corrigé**.

1. Un premier **détecteur de zone** (« abandon ») : en zone, un attaquant qui bouge sans écran n'est pas suivi par son défenseur.
2. Un **étiquetage à l'aveugle** : tu as regardé 30 clips et noté la défense sans connaître l'avis du détecteur.
   Résultat : 52 % d'accord, à peine mieux que le hasard. Le détecteur est abandonné.
3. Un **deuxième tour** : de nouveaux signaux, appris sur tes étiquettes (distance défenseur → joueur, changements de
   matchup, switchs sur écran), 20 nouveaux clips tirés au hasard avec une proposition argumentée.
4. Conclusion : la zone est rare (environ 5 % des actions). L'axe utile devient **individuelle vs individuelle avec
   switchs**, détecté sans erreur par SkillCorner.
5. Le **tableau croisé final** : points attendus concédés par tactique offensive (pick-and-roll, handoff, isolation…) contre chaque défense.
""",
    "entrees": [
        "Les attaques placées d'au moins 4 s (`T.halfcourt_chances`) et les positions toutes les 0,4 s (`T.sample_positions`, mis en cache).",
        "Tes deux fiches d'étiquetage remplies : `etiquetage/Etiquetage_defense.xlsx` et `etiquetage/tour2/Etiquetage_defense_tour2.xlsx`.",
        "Les clés de tirage : `cache/etiquetage_cle.csv` et `cache/etiquetage_tour2_cle.csv`.",
    ],
    "sorties": [
        "Les clips d'étiquetage (GIF + MP4) et leurs galeries HTML dans `etiquetage/` et `etiquetage/tour2/`.",
        "Les fiches Excel d'étiquetage, créées une seule fois et JAMAIS écrasées ensuite (tes réponses sont protégées).",
        "Figures : `figures/13_attaque_vs_defense_v1_abandonnee.png` (version 1, gardée pour mémoire) et `14_attaque_vs_defense.png` (version finale).",
    ],
    "retenir": [
        "Valider un détecteur avec l'œil d'un coach, à l'aveugle, est une vraie méthode : elle a montré que le premier détecteur ne marchait pas (52 % d'accord).",
        "La zone est rare dans ces 10 matchs (≈ 5 %) : trop peu pour une conclusion. On a donc changé de question plutôt que de forcer une réponse.",
        "Tableau croisé final (tendances) : contre un pick-and-roll, la défense individuelle concède 0,89 pt par action, l'individuelle avec switchs 0,81 ; contre un handoff, 0,81 contre 0,60.",
        "Les cases avec moins de 15 actions sont marquées « trop peu » et ne sont pas colorées : on n'interprète pas ce qu'on ne peut pas mesurer.",
        "Les fichiers que tu as remplis ne sont jamais réécrits : le code vérifie qu'ils existent avant de créer quoi que ce soit.",
    ],
    "notions": [
        ("Étiquetage à l'aveugle", "le coach note les clips sans connaître la réponse du détecteur, pour ne pas être influencé."),
        ("Matchup", "l'attaquant dont un défenseur a la charge ; en zone, les matchups changent souvent sans écran."),
        ("Switch", "deux défenseurs échangent leurs joueurs sur un écran."),
        ("Tableau croisé", "un tableau lignes × colonnes (ici tactique offensive × défense) avec une valeur par case."),
        ("Graine aléatoire (random_state)", "fixe le hasard : le même tirage de clips est retrouvé à chaque exécution."),
    ],
    "cellules": {
        1: """
Imports, chargement des attaques placées et des positions échantillonnées toutes les 0,4 s, puis le premier détecteur :
`abandon_rate` calcule, pour chaque chance, la part des attaquants mobiles (hors écran) que leur défenseur laisse
partir, et en déduit une défense détectée (« individuelle » ou « zone ? »). On compte les deux catégories.
""",
        2: """
La détection équipe par équipe : nombre d'actions, taux d'abandon moyen et part des actions détectées « zone ».
""",
        3: """
**Préparer l'étiquetage à l'aveugle.** On tire 20 actions détectées « zone » et 10 « individuelle », on mélange l'ordre
(`rng.permutation`) et on numérote les clips. La clé (quel clip correspond à quelle action et à quel verdict du
détecteur) est enregistrée dans `cache/etiquetage_cle.csv`, et relue si elle existe : le tirage reste identique d'une
exécution à l'autre. On fabrique les 30 clips (les 12 dernières secondes de chaque action) et la galerie HTML.
""",
        4: """
**La feuille de réponses Excel**, créée une seule fois avec openpyxl : un onglet de consignes, un onglet « Clips » avec
une ligne par clip, des cellules jaunes à remplir et des listes déroulantes (`DataValidation`) pour la défense et la
confiance. Si la feuille existe déjà, elle n'est pas touchée.
""",
        5: """
**Comparer le détecteur à tes réponses.** On lit tes réponses (`pd.read_excel`), on les ramène à trois familles (zone,
individuelle, mixte), on les joint à la clé, puis un tableau croisé coach × détecteur et le taux d'accord. Le tableau
détaillé montre, clip par clip, ta réponse, ta confiance, l'avis du détecteur et ton commentaire.
""",
        6: """
**Version 1 du tableau croisé (abandonnée, gardée pour mémoire).** `offensive_tactic` donne la tactique offensive de
chaque action ; on joint les points et les points attendus ; la fonction `cell` résume chaque case (nombre, points,
marge, pertes). La carte de couleurs (`imshow`) colore les cases avec au moins 15 actions. Elle reposait sur le détecteur
« abandon » : comme il ne marchait pas, ce tableau n'est plus utilisé.
""",
        7: """
**Le deuxième tour.**
1) `zone_features` calcule de nouveaux signaux par action, et `screen_switches` le nombre de switchs sur écran.
2) Un modèle « zone ou pas » est appris sur tes étiquettes du premier tour (`fit_zone_model`) et donne `p_zone`.
3) On tire 20 nouvelles actions au hasard (hors celles du premier tour) ; pour chacune, `propose_defense` formule une
   proposition et ses raisons. La clé est enregistrée dans `etiquetage_tour2_cle.csv`.
4) On fabrique les clips (avec les écrans affichés quand ils arrivent), la galerie, et la feuille Excel du tour 2,
   créée une seule fois. La forme de zone est proposée sous la forme « zone 2-3 » et non « 2-3 », qu'Excel
   transformerait en date.
""",
        8: """
**Résultats du tour 2** : tableau croisé coach × proposition, taux d'accord, et vraie fréquence de la zone dans cet
échantillon tiré au hasard, avec sa marge (formule de l'écart-type d'une proportion). La dernière ligne récupère les
formes de zone notées ; si Excel a malgré tout transformé « 2-3 » en date, elle la reconvertit.
""",
        9: """
**Le tableau croisé final.** Pour chaque attaque placée : sa tactique offensive, ses points (réels et attendus), et sa
défense, « individuelle avec switchs » s'il y a eu au moins un switch sur écran, sinon « individuelle ». La fonction
`cellf` résume chaque case. La carte est colorée en bleu quand la défense concède peu et en rouge quand elle concède
beaucoup, par rapport à la moyenne ; chaque case affiche les points attendus, les points marqués et le nombre d'actions.
""",
    },
    "fonctions_locales": {
        "famille": "Ramène ta réponse détaillée (Zone 2-3, Zone 3-2…) à une famille : zone, individuelle ou mixte (fonction anonyme lambda).",
        "cell": "Résume une case du tableau croisé v1 : nombre d'actions, points, points attendus, marge, pertes.",
        "cellf": "Résume une case du tableau croisé final : actions, points attendus, points marqués, marge à 95 %, pertes.",
    },
    "exercices": [
        "Dans la cellule 9, mets `MIN_N = 25` : quelles cases deviennent « trop peu » ?",
        "Affiche le tableau croisé final pour une seule équipe en défense (filtre sur `defTeamId` avant le groupby).",
        "Regarde dans la cellule 7 les coefficients du modèle de zone (`zone_model`) : quel signal compte le plus ?",
        "Calcule la part d'actions avec au moins un switch, équipe par équipe : qui switche le plus ?",
    ],
}
