# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Le modèle de points attendus : combien vaut un tir, selon sa position, la défense et le tireur",
    "objectif": """
C'est la **brique de base** de tout le projet. Pour juger un choix de tir, il faut savoir combien vaut un tir, en
points attendus. Ce notebook construit ce modèle.

1. Il rassemble, pour chaque tir, le contexte du **tracking au moment du lâcher** : distance et angle du défenseur le
   plus proche, deuxième défenseur, défenseur qui arrive, horloge, réussite saison du tireur dans la zone.
2. Il compare plusieurs modèles en validation « un match laissé de côté », avec SkillCorner (`shotQuality`) comme référence.
3. Il retient un modèle **« portable »**, c'est-à-dire capable de noter un tir qui n'a pas eu lieu (la passe à un
   coéquipier, dans le notebook 02). Ce modèle est un « élève » qui apprend à imiter `shotQuality`.
4. Il ajoute les **lancers francs** : un tir peut provoquer une faute.
5. Il dessine la **carte contextuelle** : la valeur d'un tir partout sur le terrain, selon l'espace laissé par le défenseur.
6. Il ajoute l'ajustement **« qui tire ? »** (ton idée) : un tir ouvert ne vaut pas la même chose pour un bon et un mauvais shooteur.
""",
    "entrees": [
        "Les tirs et les tables d'événements (via `data.load_shots`, `data.load_table`).",
        "Le tracking aux images des tirs (via `tracking.frames_for_shots`, mis en cache dans `cache/shot_frames.parquet`).",
        "Les agrégats saison, pour la réussite saison du tireur (via `data.season_zone_skill`).",
    ],
    "sorties": [
        "`models/xfg_portable.joblib` : le modèle de réussite (avec l'ajustement « qui tire ? »).",
        "`models/foul.joblib` : le modèle de faute + réussite aux lancers francs + taux de « and-one ».",
        "Des tableaux de comparaison et des figures (calibration, carte contextuelle, effets du modèle).",
    ],
    "retenir": [
        "SkillCorner reste le meilleur sur un tir réellement pris (log loss 0,615) ; notre élève portable fait 0,642, puis 0,640 avec l'ajustement « qui tire ? ». La zone seule fait 0,664.",
        "On retient l'élève et non le boosting entraîné sur 0/1 : sur 10 matchs, ce dernier « collait au bruit » et inventait des tirs à 3 pts réussis à 68 % pour des positions hypothétiques.",
        "Les variables sont bornées à la plage vue à l'entraînement (1er-99e centile) : le modèle n'extrapole jamais sur un tir hypothétique bizarre.",
        "Lancers francs : réussite 76,5 %, et 22,4 % des tirs fauchés rentrent quand même (and-one). Un drive au cercle vaut donc plus que son seul panier.",
        "Ajustement « qui tire ? » : β = 0,71. Le même 3 pts ouvert vaut 33 % pour un tireur à 30 % sur la saison, 40 % pour un tireur à 40 % (36,6 % pour tous avant l'ajustement).",
        "La réussite saison est calculée SANS nos 10 matchs : sinon, fuite de données (β montait à 2,1 et le gain paraissait 10 fois plus grand).",
    ],
    "notions": [
        ("xFG / points attendus", "xFG = probabilité qu'un tir rentre ; points attendus = xFG × valeur du tir (2 ou 3), plus les lancers francs provoqués."),
        ("Validation « un match laissé de côté »", "on entraîne sur 9 matchs et on prédit le 10e, 10 fois. Plus honnête qu'un découpage au hasard, car deux tirs d'un même match se ressemblent (mêmes équipes, même jour)."),
        ("Log loss", "l'erreur d'une probabilité. Plus bas = mieux. Annoncer 90 % pour un tir raté coûte très cher."),
        ("Calibration", "un modèle est calibré si, quand il annonce 40 %, le tir rentre environ 40 % du temps. Indispensable pour comparer des options entre elles."),
        ("Boosting", "beaucoup de petits arbres de décision ajoutés les uns aux autres, chacun corrigeant les erreurs des précédents."),
        ("Contrainte monotone", "on impose au modèle le sens d'un effet connu (plus loin = moins de réussite, défenseur plus loin = plus de réussite), ce qui évite des effets absurdes appris sur le bruit."),
        ("Modèle « élève » (distillation)", "au lieu d'apprendre des paniers 0/1 (très bruités), on apprend à reproduire le shotQuality de SkillCorner, une cible continue et lisse."),
        ("Fuite de données", "quand une variable contient déjà une partie de la réponse : le modèle paraît bon, mais il triche."),
    ],
    "cellules": {
        1: """
Imports et réglages. On importe numpy, pandas, matplotlib et les briques de scikit-learn (modèles, métriques,
validation croisée, transformations), puis les modules du projet (`court`, `data`, `features`, `tracking`). On définit
une palette de couleurs (INK, MUTED, BLUE, RED, GRAY) et un style de figure sobre (fond clair, sans bordures en haut et à droite).
""",
        2: """
Construit le **tableau des tirs avec leur contexte**. Étapes :
1) `load_shots` charge les tirs ; 2) `frames_for_shots` lit le tracking aux images de chaque tir ;
3) `orientation_signs` remet le tracking dans le sens des événements ; 4) `release_positions` place tous les joueurs
autour de chaque tir ; 5) `release_features` calcule le contexte défensif (d1, d2, angle, défenseur qui ferme…).
On joint ensuite (`merge`) la **réussite saison du tireur dans la zone**. Un joueur qui n'a jamais tiré de cette zone
reçoit la réussite des tireurs occasionnels (pas la moyenne de la ligue : un pivot qui ne tire jamais à 3 pts ne doit
pas être vu comme un shooteur moyen). On ajoute aussi le volume (en log), la réussite de la ligue dans la zone et
l'angle de tir (0° = face au panier, 90° = ligne de fond).
""",
        3: """
**Contrôles de cohérence**, avant de faire confiance aux données. On vérifie que la position du tireur dans le
tracking coïncide avec la position du tir dans les événements (écart médian en ft), que notre distance au défenseur
le plus proche (`d1`) est très corrélée à celle de SkillCorner (`closestDefDist`), et quelle part des tirs a les 10
joueurs réellement vus par la caméra.
""",
        4: """
Prépare l'**échantillon de modélisation** `m`. On retire les tirs ratés sur faute (ce sont des lancers francs, pas des
tirs comptés) et les tirs désespérés au-delà de 35 ft. La cible `made` vaut 1 si le panier est réussi. Le tableau
affiché donne, par zone, le nombre de tirs, la réussite et la distance médiane du défenseur.
""",
        5: """
**Premier regard sur l'effet de la défense**, avec trois graphiques. Pour chaque variable, on découpe les tirs en 5
groupes de même taille (`pd.qcut`) et on trace la réussite moyenne de chaque groupe. On sépare les tirs près du cercle
et les tirs à 3 pts : sous le panier, le défenseur est toujours proche ET le tir rentre souvent. Mélanger les deux
ferait croire qu'un défenseur proche aide le tireur (effet de confusion).
""",
        6: """
**Le cœur du notebook : la comparaison des modèles.**
- `PORTABLE` : les variables calculables pour n'importe quel joueur à n'importe quel instant (indispensable pour noter
  une passe). `EVENT` : des variables qui n'existent que pour un tir réellement pris (catch-and-shoot, dribbles…).
- `MONO` : le sens imposé de certains effets (contraintes monotones).
- `hgb_clf` fabrique un boosting ; `logit` est une régression logistique avec des splines (courbes souples) sur la
  distance et le défenseur.
- `preds` réunit les prédictions hors échantillon de chaque modèle (grâce à `cross_val_predict` et `LeaveOneGroupOut`) :
  la zone seule, SkillCorner, la logistique, le boosting portable, le boosting complet.
- La boucle `for tr, te in cv.split(...)` entraîne l'**élève** : un boosting de régression qui apprend `shotQuality`
  sur 9 matchs et prédit le 10e.
- `scores` calcule log loss, Brier et AUC ; le tableau final classe les modèles du meilleur au moins bon.
""",
        7: """
**Courbe de calibration** de trois modèles. On découpe les tirs en 8 groupes selon la probabilité prédite, puis on
compare la probabilité moyenne prédite et la réussite réellement observée de chaque groupe. Un modèle parfaitement
calibré suit la diagonale pointillée.
""",
        8: """
**Les lancers francs.** Le modèle de faute prédit la probabilité qu'un tir soit fauché, à partir de la distance et de la
défense (`xm.foul_pipeline`). On l'évalue en validation « match laissé de côté », face à un simple taux par zone. On
mesure ensuite deux constantes : la réussite aux lancers francs (`FT_PCT`) et la part des tirs fauchés qui rentrent
quand même (`MAKE_FOULED`). Enfin, on entraîne le modèle sur tous les tirs et on le sauvegarde (`xm.save_foul`).
Le tableau compare, par zone, les fautes réelles et prédites.
""",
        9: """
**Le modèle final et la carte contextuelle.**
1) On entraîne l'élève sur tous les tirs, variables bornées entre le 1er et le 99e centile (`clip`), et on le sauvegarde
   (`xm.save`).
2) On construit une grille de points sur le demi-terrain (`np.meshgrid`, un point tous les 0,5 ft).
3) `grid_xpts` calcule les points attendus en chaque point de la grille pour un contexte défensif fixé (défenseur à
   2, 4 ou 8 ft), lancers francs compris. Au-delà de 28 ft, on n'affiche rien (pas d'extrapolation).
4) On trace les trois cartes côte à côte avec une palette rouge (en dessous d'environ 1,08 point) → bleu (au-dessus).
""",
        10: """
**Lire ce que le modèle a appris** grâce à la dépendance partielle : pour une variable (distance du défenseur, angle,
défenseur qui ferme, réussite saison du tireur), on la fait varier en gardant les autres à leurs valeurs habituelles,
et on trace la probabilité prédite moyenne.
""",
        11: """
Affiche simplement où le modèle a été sauvegardé et son nom : un contrôle visuel que la sauvegarde a bien eu lieu.
""",
        12: """
**L'ajustement « qui tire ? »** (section 5 bis).
1) `pipeline.evaluate_xfg` compare SkillCorner et notre modèle, sans et avec l'ajustement, en validation « match laissé
   de côté » (β réappris dans chaque pli). Le tableau affiche les log loss.
2) `xm.shooter_delta` calcule l'écart logit entre le tireur et la ligue ; `xm.fit_skill_beta` apprend β sur les vrais
   paniers, d'abord pour notre modèle puis pour SkillCorner.
3) `xm.set_skill_adjustment` ajoute l'ajustement au modèle sauvegardé.
4) Exemple : le même tir à 3 pts ouvert, pour un tireur à 30 %, 35 % et 40 % sur la saison, avant et après l'ajustement.
""",
        13: """
Vérifie l'effet de l'ajustement sur les vrais tirs à 3 pts. On classe les tireurs en trois groupes de même taille selon
leur réussite saison (faible, moyen, bon) et on compare, pour chaque groupe, la réussite réelle et la prédiction du
modèle avant et après l'ajustement. Le calcul est fait sur tous les tirs à 3 pts, puis sur les tirs ouverts (défenseur à
plus de 6 ft). `.style.format` affiche les nombres en pourcentages.
""",
    },
    "fonctions_locales": {
        "hgb_clf": "Fabrique un boosting de classification avec les réglages du projet et les contraintes monotones des colonnes données.",
        "scores": "Calcule log loss, Brier, AUC et moyenne prédite d'un vecteur de probabilités.",
        "grid_xpts": "Points attendus en chaque point de la grille du terrain, pour un contexte défensif donné (distance, angle, défenseur qui ferme, horloge).",
        "show": "Petit résumé par groupe de tireurs (fonction anonyme lambda) : tirs, réussite saison, réussite réelle, modèle avant / après.",
    },
    "exercices": [
        "Dans la cellule 6, retire `shooter_zone_fg` de `PORTABLE` : de combien le log loss de l'élève se dégrade-t-il ?",
        "Dans la cellule 9, change le contexte de la carte : `grid_xpts(4, angle=120)` (défenseur derrière le tireur) ou `closing=8` (défenseur qui arrive à 8 ft/s).",
        "Refais le tableau de la cellule 6 en ne gardant que les tirs où les 10 joueurs sont détectés (`m[m.n_detected == 10]`) : les conclusions changent-elles ?",
        "Dans la cellule 12, remplace 0.30 / 0.35 / 0.40 par la réussite saison d'un joueur précis (voir `data.season_zone_skill()`).",
        "Ajoute une variable au modèle (par exemple la vitesse du tireur) et regarde si le log loss baisse.",
    ],
}
