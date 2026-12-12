# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Build-ups défensifs : quelles réponses de la défense font chuter la qualité des tirs ?",
    "objectif": """
Ce notebook regarde le match **du côté de la défense**. Pour chaque chance en attaque placée, SkillCorner détecte les
réponses de la défense : la couverture d'un pick (switch, over, under, ice…), d'un handoff, d'un écran sans ballon, les
closeouts. On se demande :

1. **Quelle couverture concède le moins**, à situation égale (même type d'écran) ?
2. Le résultat tient-il si on change la façon d'attribuer la couverture à l'action (**robustesse**) ?
3. Quels **build-ups défensifs** (enchaînements de réponses) concèdent le moins ?
4. Un replay par build-up défensif, réuni dans une galerie.
5. Une piste exploratoire sur la **défense de zone**.

La mesure est toujours la même : les **points attendus concédés par chance** (qualité des tirs laissés à l'adversaire,
lancers francs compris), avec une marge du hasard à 95 %.
""",
    "entrees": [
        "Les tirs, les chances et leurs issues (`sq.chance_outcomes`), les actions défensives (`sq.defensive_actions`).",
        "Les tables `picks`, `handoffs`, `off_ball_screens`, `matchups`.",
        "Le tracking, pour les replays.",
    ],
    "sorties": [
        "Figures : `figures/11_couvertures.png`, `12_build_ups_defensifs.png`.",
        "Replays GIF + MP4 et galerie HTML dans `figures/replays/build_ups_defensifs/`.",
    ],
    "retenir": [
        "On ne compare que les chances en attaque placée (pas de transition, pas de fin de période).",
        "Les écarts entre couvertures sont souvent dans la marge du hasard : 10 matchs, c'est peu. On parle de tendances, pas de certitudes.",
        "Robustesse : que l'on prenne la dernière couverture de la chance, la première, ou celle de l'écran qui mène directement au tir, le SENS de chaque écart reste le même.",
        "La marge à 95 % (1,96 × écart-type / racine du nombre de chances) dit si un écart peut venir du seul hasard.",
        "L'indice de zone de la section 3 est une première piste ; le notebook 07 l'a remplacé par des signaux validés avec tes étiquettes de coach.",
    ],
    "notions": [
        ("Couverture de pick", "la réponse du défenseur du porteur sur un écran : switch (on échange les joueurs), over (passer au-dessus de l'écran), under (passer en dessous), ice / weak (pousser le porteur loin de l'écran)…"),
        ("Points attendus concédés", "la somme des points attendus des tirs de la chance (shotQuality de SkillCorner) + lancers francs × réussite de la ligue."),
        ("Marge à 95 %", "l'incertitude d'une moyenne : si deux intervalles se chevauchent largement, l'écart peut venir du hasard."),
        ("apply avec include_groups=False", "applique une fonction à chaque groupe sans repasser la colonne de groupement (évite un avertissement de pandas)."),
    ],
    "cellules": {
        1: """
Imports, chargement et préparation du tableau des chances `ch` : chaque chance avec ses points (réels et attendus), son
issue, le pattern de ses réponses défensives, la case de son dernier tir et le nom de l'équipe en défense. On retire les
transitions et les fins de période. La fonction `bilan` résume un groupe de chances : nombre, points attendus moyens,
marge à 95 %, points réels, part de pertes.
""",
        2: """
**Chaque couverture, à situation égale.** Pour chaque famille d'écran (pick, handoff, écran sans ballon), on prend la
dernière couverture de la chance, on joint aux chances, puis `bilan` par couverture (au moins 15 chances). Le graphique
montre un point par couverture avec sa marge (barre grise) ; plus c'est à gauche, moins la défense concède.
""",
        3: """
La même question pour le **défenseur de l'écran** sur les picks (`scrDefType` : soft = il recule, show = il sort
brièvement sur le porteur…).
""",
        4: """
**Robustesse.** Une chance peut contenir plusieurs écrans : quelle couverture lui attribuer ? On teste trois versions
(la dernière, la première, celle de l'écran « direct » qui mène au tir) et on recalcule les écarts pour quelques
comparaisons clés (switch plutôt que over, trail plutôt que whip…). Un écart est « significatif » s'il dépasse la marge
combinée des deux couvertures (`np.hypot` des deux marges). Le tableau final met les trois versions côte à côte.
""",
        5: """
**Les build-ups défensifs** (au moins 20 chances) : `bilan` par pattern, plus la case typique du tir concédé. Le
graphique montre les points attendus concédés avec leur marge (points bleus) et les points réellement concédés
(croix) ; en haut, la défense concède le moins.
""",
        6: """
**Un replay par build-up défensif.** Fonctions :
- `issue` décrit la fin de la chance (tir réussi / manqué / faute depuis telle case, perte de balle…) ;
- `debut` choisit l'image de départ pour montrer les 3 dernières réponses défensives ;
- `slug` fabrique un nom de fichier propre.
Pour chaque build-up, on choisit la chance typique (points attendus les plus proches de la moyenne du build-up), on
fabrique son replay (`replay_window`) et on écrit la galerie HTML (`write_gallery`).
""",
        7: """
Affiche le replay d'un build-up défensif précis : change `RANG` pour en voir un autre.
""",
        8: """
**Piste exploratoire sur la zone.** En défense de zone, les défenseurs changent souvent de joueur à marquer sans que ce
soit un switch sur écran. On compte les changements de matchup par chance, on retire les switchs (×2), on ramène à 10 s
de jeu : c'est l'`indice_zone`. On le résume par équipe, puis on coupe les chances en trois profils (individuelle stricte,
intermédiaire, « zone » ?) et on compare ce qu'elles concèdent.
""",
    },
    "fonctions_locales": {
        "bilan": "Résume un groupe de chances : nombre, points attendus concédés, marge à 95 %, points réels, part de pertes.",
        "issue": "Décrit la fin d'une chance (image, texte de l'issue, tireur éventuel) pour la légende du replay.",
        "debut": "Image de départ d'un replay pour que les 3 dernières réponses défensives soient visibles.",
        "slug": "Transforme un texte en nom de fichier (sans accents ni caractères spéciaux).",
    },
    "exercices": [
        "Dans la cellule 2, baisse le seuil à 10 chances (`t.chances >= 10`) : quelles couvertures rares apparaissent ?",
        "Ajoute la colonne `pts_reels` au graphique de la cellule 2 (par exemple avec des croix) : points réels et attendus racontent-ils la même histoire ?",
        "Dans la cellule 5, passe `MIN_N` à 30 : quels build-ups restent ?",
        "Calcule, pour une équipe de ton choix, la répartition de ses couvertures de pick (`dact[dact.family == \"pick\"]`).",
    ],
}
