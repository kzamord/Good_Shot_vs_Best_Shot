# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Exploration des tirs : l'échiquier, la distance, le type de tir, les build-ups et les replays",
    "objectif": """
Ce notebook répond à tes premières questions d'observateur de basket, avant tout modèle :

1. **Où tire-t-on et qu'est-ce que ça rapporte ?** Le terrain est découpé en un échiquier de cases de 5 ft (A1 à J7) ;
   pour chaque case on compte les tirs, la réussite et les points par tir, lancers francs compris.
2. **La distance** : la répartition des tirs et ce qu'ils rapportent, tranche par tranche.
3. **Le type de tir** (layup, pull-up, catch-and-shoot…) selon la distance et la zone.
4. **Les build-ups** : la suite des actions juste avant le tir (pick → drive → passe → tir…) et la qualité des tirs
   qu'elles créent.
5. **Les replays** : recréer une action en animation à partir du tracking, puis une galerie avec un exemple par build-up.
""",
    "entrees": [
        "Les tirs (`data.load_shots`), les lancers francs, les chances, les drives et les actions de chaque chance (`sequences.chance_actions`).",
        "Le tracking, pour les replays (cache des tirs + lecture du fichier de tracking du match).",
    ],
    "sorties": [
        "Figures : `figures/05a_plateau.png`, `05_echiquier.png`, `06_build_ups.png`, `07_build_ups_attaque.png`.",
        "Replays GIF + MP4 dans `figures/replays/`, et deux galeries HTML : `build_ups/index.html` et `build_ups_attaque/index.html`.",
    ],
    "retenir": [
        "Les cases près du cercle sont les plus rentables, les cases de mi-distance les moins rentables : la carte confirme le raisonnement « D'Antoni ».",
        "Avec les lancers francs, les cases du cercle gagnent encore en valeur : les drives au cercle provoquent des fautes.",
        "Points marqués et points attendus (qualité des tirs créés) se suivent, mais le second est moins bruité : c'est lui qu'on utilise pour comparer les build-ups.",
        "On distingue deux vues des build-ups : la vue complète, et la vue « attaque » où les closeouts (une action de la défense) sont retirés et chaque écran garde son nom.",
        "Un replay est fabriqué à partir des positions du tracking : les joueurs hors caméra (positions estimées par SkillCorner) sont dessinés en creux.",
    ],
    "notions": [
        ("Échiquier", "le demi-terrain découpé en carrés de 5 ft ; colonnes A à J de gauche à droite, rangées 1 à 7 depuis la ligne de fond."),
        ("Build-up", "la suite des dernières actions nommées d'une chance avant le tir (pick, handoff, drive, passe…)."),
        ("Closeout", "le défenseur qui sprinte vers un tireur pour le gêner : c'est une action de la défense."),
        ("Points attendus d'un tir (ici)", "shotQuality de SkillCorner × valeur du tir : la qualité du tir créé, indépendamment de la réussite."),
        ("Histogramme 2D", "on compte les tirs dans chaque case d'une grille ; c'est ce que fait np.histogram2d."),
    ],
    "cellules": {
        1: """
Imports, palettes et chargement des tirs. On retire les tirs ratés sur faute (ce sont des lancers francs), puis on
ajoute deux colonnes : `pts` (points réellement marqués : 0, 2 ou 3) et `xpts` (points attendus selon SkillCorner =
shotQuality / 100 × valeur). `CAT` est une palette fixe de couleurs pour les catégories, `SEQ` une palette claire →
foncée, `DIV` une palette rouge → bleu.
""",
        2: """
**Le plateau de l'échiquier.** `C.chess_square` donne la case de chaque tir. On calcule les bords (`Y_EDGES`,
`X_EDGES`) et les centres des cases, puis on dessine un damier clair / foncé comme aux échecs, avec le nom de chaque
case. La fonction `coords` écrit les lettres des colonnes et les numéros des rangées autour du terrain. La figure est
enregistrée dans `05a_plateau.png`.
""",
        3: """
**L'échiquier des tirs, en 5 panneaux.** On ajoute d'abord à chaque tir les points des lancers francs qu'il a
provoqués. La fonction `h2` compte (ou somme) les tirs dans chaque case avec `np.histogram2d`. On calcule le nombre de
tirs tentés, les tirs réussis, le pourcentage de réussite, les points par tir et les points par tentative lancers
francs compris. Les cases avec moins de 8 tirs sont masquées (`MIN_TIRS`). Chaque panneau colore les cases
(`pcolormesh`) et écrit la valeur au centre.
""",
        4: """
**Le tableau des cases** : pour chaque case, le nombre de tirs, la réussite, les points par tir (avec et sans lancers
francs) et le **tir typique**, c'est-à-dire le type de tir le plus fréquent de la case (`value_counts().index[0]`).
`query("tirs >= @MIN_TIRS")` garde les cases assez fournies ; le `@` permet d'utiliser une variable Python dans la requête.
""",
        5: """
**La distance de tir**, en deux graphiques. À gauche : l'histogramme empilé des distances, tirs à 2 pts et à 3 pts,
avec la ligne à 3 pts. À droite : par tranches de 2 ft (au moins 15 tirs), les points réellement marqués par tir et
les points attendus. Le tableau `g` affiché à la fin donne les chiffres de la courbe.
""",
        6: """
**Quel type de tir à quelle distance ?** On garde les 7 types les plus fréquents (les autres deviennent « autres »),
on découpe la distance en 6 tranches, puis `pd.crosstab(..., normalize="index")` donne, pour chaque tranche, la part
de chaque type. Le graphique en barres horizontales empilées montre ces parts ; les pourcentages de 8 % ou plus sont
écrits dans les barres.
""",
        7: """
Le même croisement par **zone × type de tir**, avec la réussite, les points par tir et les points attendus de chaque
combinaison (au moins 10 tirs).
""",
        8: """
**Les build-ups.** `chance_actions` liste toutes les actions nommées de chaque chance ; `shot_buildups` en déduit, pour
chaque tir, la liste des actions avant le tir, la dernière action, le contexte (transition, rebond offensif, attaque
placée) et le **pattern** des 3 dernières étapes. On calcule aussi la vue « attaque » (`simplify` sans fusionner les
écrans, closeouts retirés). La fonction `agg` résume par contexte, puis par dernière action.
""",
        9: """
**Le graphique des build-ups** les plus fréquents (au moins `MIN_N` = 20 tirs), classés par points attendus : la barre
bleue = la qualité des tirs créés, le point noir = les points réellement marqués. La ligne pointillée = la moyenne de
tous les tirs. La figure est enregistrée (`06_build_ups.png`) et le tableau est affiché.
""",
        10: """
**La vue « attaque »** : la même figure avec les build-ups sans closeouts et les écrans nommés (pick, handoff, écran sans
ballon). Les barres sont bleues quand le build-up contient un écran, grises sinon ; la légende est construite à la main
avec `Patch` et `Line2D`. La première ligne affiche la part des tirs précédés d'au moins un pick, un écran sans ballon
ou un handoff.
""",
        11: """
**Zoom sur les drives** : d'où ils partent (`category`) et comment ils se terminent (`endType`), dans un tableau croisé
avec les totaux (`margins=True`) ; puis la part de drives qui débordent le défenseur (`blowby`) par catégorie.
""",
        12: """
**Le replay d'une action.** On prépare le sens du terrain et les noms des joueurs, puis la fonction `rejouer` :
1) retrouve le tir et sa chance ; 2) choisit le début du replay (au plus 14 s avant le tir) et la fin (juste après) ;
3) lit le tracking de ce passage (`play_frames`) ; 4) prépare les légendes des actions (pick, passe…) et du tir ;
5) construit l'animation (`animate_play`) et l'enregistre en GIF et en MP4. Si le replay existe déjà, il n'est pas
refait (`REFAIRE = False`), car chaque replay prend environ 30 s. Exemple : un 3 pts réussi après pick → drive → passe.
""",
        13: """
**Un replay par build-up**, réuni dans une galerie HTML.
- On compte d'abord combien de joueurs sont réellement vus par la caméra à chaque tir (`n_detected`).
- `debut_build_up` choisit où commencer le replay pour montrer tout le build-up : juste avant la première des
  3 dernières étapes (pour un rebond offensif, 2,5 s avant pour voir le tir raté ; pour une transition, au début de la chance).
- `slug` transforme le nom d'un pattern en nom de fichier sans accents ni espaces.
- `galerie_build_ups` choisit, pour chaque build-up, un tir typique (points attendus proches de la moyenne du
  build-up, 10 joueurs détectés si possible), fabrique son replay et écrit la page HTML avec les vidéos.
""",
        14: """
Affiche le replay d'un build-up précis de la galerie « attaque » : change `RANG` (la colonne « rang » du tableau
précédent) pour en regarder un autre.
""",
    },
    "fonctions_locales": {
        "coords": "Écrit les lettres des colonnes (A-J) et les numéros des rangées (1-7) autour de l'échiquier et règle les limites du graphique.",
        "h2": "Compte (ou somme, avec des poids) les tirs dans chaque case de l'échiquier (fonction anonyme lambda autour de np.histogram2d).",
        "agg": "Résumé par groupe (fonction anonyme lambda) : tirs, réussite, points par tir, points attendus.",
        "rejouer": "Fabrique le replay GIF + MP4 d'un tir à partir du tracking, avec les légendes des actions ; ne refait rien s'il existe déjà.",
        "debut_build_up": "Choisit l'image de départ d'un replay pour que tout le build-up (3 dernières étapes) soit visible.",
        "slug": "Transforme un texte en nom de fichier (sans accents, flèches ni espaces).",
        "galerie_build_ups": "Pour chaque build-up : choisit un tir typique, fabrique son replay et écrit une galerie HTML.",
    },
    "exercices": [
        "Dans la cellule 2-3, change `MIN_TIRS` à 15 : quelles cases disparaissent de l'échiquier ?",
        "Dans la cellule 9, mets `MIN_N = 10` : quels build-ups rares apparaissent, et sont-ils plus ou moins rentables ?",
        "Dans la cellule 12, choisis un autre tir pour `SHOT_ID` (par exemple un tir d'isolation) et regarde son replay.",
        "Calcule la réussite des tirs à 3 pts du coin gauche et du coin droit séparément (`shots.groupby(\"zone\")`).",
        "Ajoute au tableau de la cellule 4 la distance médiane du défenseur… (indice : il faut joindre le contexte du notebook 01).",
    ],
}
