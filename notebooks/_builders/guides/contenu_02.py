# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Good shot vs best shot : le tir pris était-il la meilleure option du moment ?",
    "objectif": """
C'est **l'idée centrale du projet** (idée A). Au moment où le tireur lâche le ballon, on compare :

- la valeur du **tir qu'il a pris** ;
- la valeur d'une **passe à chacun de ses coéquipiers**, chacun évalué là où il pourrait recevoir et tirer, une fois
  que la défense s'est replacée pendant la passe, et en tenant compte du risque que la passe soit interceptée ;
- la valeur de **garder le ballon** pour continuer l'attaque, qui dépend du temps restant sur l'horloge des tirs.

Un tir est signalé quand une passe valait au moins 0,2 point de plus (**« passe meilleure »**) ou quand garder le ballon
valait au moins 0,2 point de plus (**« trop tôt »**). Le notebook classe aussi les joueurs et les équipes, et vérifie que
les conclusions tiennent quand on change les hypothèses.
""",
    "entrees": [
        "Les tirs, le tracking aux tirs, les effectifs et la réussite saison (comme au notebook 01).",
        "Les modèles `models/xfg_portable.joblib` et `models/foul.joblib` (notebook 01), et `models/turnover.joblib` (notebook 08).",
        "La table `passes` pour mesurer la vitesse d'une passe.",
    ],
    "sorties": [
        "`cache/decisions.parquet` : une ligne par tir avec toutes les valeurs (tir pris, meilleure passe, garder, verdicts). Réutilisé par les notebooks 09, 10 et 11.",
        "Figures : histogramme des écarts, courbe « garder le ballon », exemple sur le terrain, nuage de points des joueurs.",
    ],
    "retenir": [
        "1 385 tirs analysés ; en moyenne 3,5 passes possibles par tir (sur 4 coéquipiers).",
        "32 % des tirs avaient une passe nettement meilleure ; 5 % étaient pris trop tôt (70 tirs, après correction de l'horloge remise à 24 s au moment du tir, qui en créait 8 faux).",
        "Les tirs signalés ont réellement rapporté 0,61 point, contre 1,12 pour les autres : la mesure repère bien les mauvais choix.",
        "Une seule valeur par tir réellement pris, partout : le shotQuality de SkillCorner, ajusté au tireur, lancers francs compris (le meilleur modèle pour un tir qui a eu lieu). Les passes, tirs hypothétiques, sont notées avec notre modèle portable.",
        "Garder le ballon vaut 0,84 pt avec 20 s sur l'horloge, 0,77 à 8 s et 0,73 à 2 s : le seuil d'un « bon tir » baisse au fil de l'horloge.",
        "Les floaters et les pull-ups sont les tirs les plus souvent signalés ; les dunks et les catch-and-shoot le moins.",
        "Si le vrai risque de perte des passes est 2 ou 3 fois plus élevé, la part « passe meilleure » tombe à 28 % puis 24 % : la conclusion tient.",
    ],
    "notions": [
        ("Option", "un choix possible du porteur : tirer, garder le ballon, ou passer à l'un des 4 coéquipiers."),
        ("Écart", "valeur du tir pris − valeur de la meilleure passe. Positif : le tireur a pris la meilleure option ; négatif : un coéquipier offrait mieux."),
        ("Modèle cinématique", "pendant le vol du ballon et le temps de réception, chaque défenseur garde son élan puis le premier qui peut arriver ferme sur le receveur (validé au notebook 04 sur 555 vraies passes)."),
        ("Valeur de continuation", "ce que rapporte en moyenne la suite d'une action quand le porteur garde le ballon, selon le temps restant."),
        ("Régression isotonique", "une courbe qui ne peut que monter (ou rester plate) : plus il reste de temps, plus garder le ballon vaut cher."),
        ("Biais du maximum", "prendre la meilleure de 4 options estimées avec du bruit gonfle un peu sa valeur : la part « passe meilleure » est légèrement surestimée."),
    ],
    "cellules": {
        1: """
Imports et style. En plus des bibliothèques habituelles, on importe les modules du projet utiles ici : `options`
(valeur des options), `sequences` (valeur de la suite d'une action), `turnovers` (risque de perte), `model` (xFG et
points attendus). `DIV` est la palette rouge → bleu utilisée pour colorer les options.
""",
        2: """
Recharge tout ce qu'a préparé le notebook 01 : les tirs, le tracking aux tirs (lu dans le cache, donc instantané), le
sens du terrain, les positions de tous les joueurs à chaque tir, la réussite saison, les effectifs (pour afficher les
noms) et les deux modèles sauvegardés (réussite et fautes).
""",
        3: """
**Calibrations tirées des données**, pour ne rien inventer :
- la vitesse d'une passe (`PASS_SPEED`) = la médiane de distance / durée de vol sur les vraies passes réussies de plus de 8 ft ;
- le temps entre la réception et le tir (`CATCH_TIME`) = la médiane du temps de tir des catch-and-shoot ;
- les paramètres de la défense (`DEFENSE`) viennent du modèle cinématique (notebook 04) ;
- le modèle de risque de perte (notebook 08) ;
- `MAX_DIST` : au-delà de 28,5 ft, aucun tir d'entraînement, donc on ne note pas l'option.
""",
        4: """
**La valeur de chaque option.** C'est la cellule la plus importante.
1) `candidate_features` crée une ligne par (tir, attaquant) avec les variables du modèle comme si ce joueur tirait.
2) `add_risk` ajoute le risque que la passe vers lui soit perdue.
3) `apply_kinematic` recalcule son option là où il pourra tirer, après le replacement de la défense.
4) On calcule xFG et points attendus ; une passe perdue vaut 0, d'où `xpts = (1 − p_perte) × xpts_brut`.
5) Pour chaque tir, on garde la **meilleure passe** avec `idxmax`.
6) Le tir réellement pris reçoit sa valeur officielle : shotQuality + ajustement au tireur + lancers francs (`skillcorner_xfg` puis `xpts_from_xfg`).
7) `ecart` = tir pris − meilleure passe. On retire les tip-ins (pas de choix possible) et les tirs au-delà de 35 ft.
8) `release_shot_clock` relit l'horloge des 24 s au lâcher du ballon : la plus petite des valeurs lues 0, 5 et 10 images
   avant le tir (avancées du temps écoulé). Elle est parfois remise à 24 s pile au moment du tir (ballon qui quitte la
   main ou touche le cercle) : lue telle quelle, un tir en attaque placée semblait pris avec 24 s à jouer.
""",
        5: """
**Combien de tirs avaient mieux à côté ?** Un tir est signalé si l'écart est inférieur à −0,2 point (environ 10 points
de réussite pour un tir à 2 pts). L'histogramme montre la répartition des écarts ; la ligne rouge pointillée marque le
seuil. La fonction `by` résume ensuite par type de tir, puis par tranche d'horloge (`pd.cut` découpe l'horloge en
0-4 s, 4-8 s, 8-14 s, 14-24 s).
""",
        6: """
**La troisième option : garder le ballon.**
1) `chance_outcomes` donne la valeur (SkillCorner) de chaque action ; `continuation_curve` en tire la valeur de
   « garder le ballon » selon le temps restant (le plus petit entre l'horloge des tirs et l'horloge du match).
2) Pour chaque tir, `garder` = la valeur de la courbe au temps restant ; le tir est **« trop tôt »** s'il valait au
   moins 0,2 point de moins. Si l'horloge est inconnue (7 tirs), pas de valeur « garder » ni de verdict « trop tôt »
   (`np.where` met NaN) : avant, on supposait 24 s, ce qui créait de faux « trop tôt ».
3) Le graphique superpose la courbe ajustée (bleu), les moyennes réelles par tranche de 2 s (points bleus) et la
   valeur moyenne des tirs pris (rouge).
""",
        7: """
Le bilan des deux verdicts : part des tirs avec une passe meilleure, part des tirs trop tôt, et part de l'un ou de
l'autre. Puis deux tableaux, par tranche d'horloge et par type de tir.
""",
        8: """
Sauvegarde le tableau `res` (une ligne par tir, toutes les valeurs et les verdicts) dans `cache/decisions.parquet`.
Les notebooks 09 (replays), 10 (outil coach) et 11 (Popovich vs D'Antoni) le relisent au lieu de tout recalculer.
""",
        9: """
**Un exemple concret sur le terrain.** La fonction `plot_option_snapshot` dessine, au moment du tir : le tireur
(gros cercle), chaque coéquipier coloré par la valeur de la passe vers lui (dessiné là où il pourrait tirer), les
défenseurs (croix grises) et les lignes de passe (en rouge si la passe est risquée ou hors de portée). On l'applique
au tir où l'écart est le plus grand, parmi ceux où les 10 joueurs sont réellement vus par la caméra.
""",
        10: """
**Qui choisit bien ses tirs ?** On résume par joueur (au moins 15 tirs) : valeur moyenne des tirs pris, écart moyen
avec la meilleure passe, part de tirs signalés. Le nuage de points (style SkillCorner, via `skillcornerviz`) met en
bleu les 3 meilleurs et en rouge les 3 moins bons selon l'écart moyen. Attention : sur 10 matchs, ces classements de
joueurs restent fragiles.
""",
        11: """
Le même résumé par équipe : on ajoute le nom de l'équipe en attaque, puis on groupe par équipe.
""",
        12: """
**Test de robustesse** : on compare les moyennes sur tous les tirs et sur les seuls tirs où les 10 joueurs sont
détectés par la caméra (positions mesurées et non estimées). Si les chiffres restent proches, les joueurs hors caméra
ne faussent pas le résultat.
""",
        13: """
**Sensibilité au risque de perte.** Le modèle de risque apprend sur les passes réellement tentées : il sous-estime
probablement le risque des passes que personne n'a osé lancer. On recalcule donc la part « passe meilleure » si le
vrai risque était 2, 3 ou 5 fois plus élevé, et avec l'ancienne règle simple (passe exclue si un défenseur est à
moins de 2 ft de la ligne de passe).
""",
    },
    "fonctions_locales": {
        "by": "Résumé par groupe (fonction anonyme lambda) : nombre de tirs, écart moyen, part « passe meilleure », valeur moyenne du tir pris.",
        "plot_option_snapshot": "Dessine le terrain au moment d'un tir avec la valeur de chaque option et les lignes de passe.",
    },
    "exercices": [
        "Change `SEUIL = 0.2` en 0.1 puis 0.3 (cellule 5) : comment évolue la part de tirs signalés ?",
        "Dans la cellule 3, essaie `DEFENSE = {**arrival.PARAMS, \"vmax\": 13}` (défense plus rapide) : les passes valent-elles moins ?",
        "Dans la cellule 9, remplace `.index[0]` par `.index[1]`, `[2]`… pour voir d'autres exemples de passes manquées.",
        "Affiche les 10 tirs « trop tôt » les plus nets : `res[res.trop_tot].assign(d=res.xpts_pris - res.garder).sort_values(\"d\").head(10)`.",
        "Dans la cellule 10, passe le minimum à 25 tirs (`query(\"tirs >= 25\")`) : le classement change-t-il beaucoup ?",
    ],
}
