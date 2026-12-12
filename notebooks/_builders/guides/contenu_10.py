# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "L'outil du coach vidéo : l'index d'un match et les replays des actions clés",
    "objectif": """
Ce notebook transforme l'analyse en **outil de travail pour un staff**. Pour un match, il produit l'index de toutes
les actions (chances), numérotées dans l'ordre, avec :

- **quand** : quart-temps, horloge, minute, et position dans la vidéo de diffusion (pour aller directement au bon moment) ;
- **quoi** : le score, l'équipe en attaque, le contexte, le build-up offensif, la défense et ses réponses, l'issue, le joueur, la case ;
- **le jugement** : les points marqués et attendus, le verdict de la décision, et les **actions clés ★** à revoir
  (passe manquée, tir trop tôt, excellent choix, perte de balle), chacune avec son replay.

Le résultat est une page HTML filtrable (avec un lecteur vidéo) et un fichier Excel. Les libellés sont en anglais.
""",
    "entrees": [
        "Les modèles, la courbe « garder le ballon » et `cache/decisions.parquet` (notebook 02).",
        "Les chances, les actions offensives et défensives, les pertes de balle, le tracking.",
    ],
    "sorties": [
        "`matchs/<gameId>/index_video.html` : la page de l'index (filtres, recherche, lecteur).",
        "`matchs/<gameId>/index_video.xlsx` : le même index en Excel avec filtres.",
        "`matchs/<gameId>/clips/action_NNN.mp4` : un replay par action clé.",
    ],
    "retenir": [
        "Manresa – Granada : 216 actions, dont 79 actions clés avec replay.",
        "Un replay de tir montre la valeur des options en direct ; un replay de perte de balle montre simplement l'action (les 10 dernières secondes).",
        "Un replay déjà présent n'est jamais refait : relancer le notebook ne coûte que les nouveaux clips.",
        "Compter environ 30 s par replay, soit 30 à 40 minutes pour les actions clés d'un match ; `TOUS = True` lance les 10 matchs.",
        "L'application Streamlit réutilise directement ces replays quand ils existent.",
    ],
    "notions": [
        ("Chance", "une séquence d'attaque continue d'une équipe ; un rebond offensif ouvre une nouvelle chance dans la même possession."),
        ("Temps vidéo", "la position de l'action dans la vidéo de diffusion (colonne startWallClock de SkillCorner, en millisecondes)."),
        ("Action clé ★", "une action à revoir en priorité : passe manquée (une passe valait au moins 0,3 pt de plus), tir trop tôt, excellent choix, perte de balle. Quand un tir est à la fois une passe manquée et un tir trop tôt, les deux étiquettes sont affichées (« ★ missed pass · too early »)."),
    ],
    "cellules": {
        1: """
Prépare les données et les modèles, comme au notebook 09, puis affiche la liste des 10 matchs avec leurs équipes
(obtenues via les métadonnées de `report.match_index`).
""",
        2: """
**Trois fonctions et la construction d'un match.**
- `sign_of` donne le sens du terrain pour un match, une période et une équipe.
- `clip_for` fabrique le replay d'une action clé : pour un tir, le replay « en direct » des 8 dernières secondes avec
  la valeur des options ; pour une perte de balle (ou une action sans tir), un replay simple des 10 dernières secondes
  avec l'issue affichée. Le fichier n'est pas refait s'il existe déjà.
- `build_match` construit l'index (`report.match_index`), fabrique les replays des actions clés, puis écrit la page
  HTML et le fichier Excel.
On l'applique à `GAME_ID` et on affiche les 15 premières actions clés.
""",
        3: """
Lance les 10 matchs d'un coup si tu passes `TOUS` à `True` (long : environ 30 minutes par match).
""",
    },
    "fonctions_locales": {
        "sign_of": "Sens du terrain (+1 ou −1) pour un match, une période et une équipe en attaque.",
        "clip_for": "Fabrique (ou retrouve) le replay MP4 d'une action clé : en direct pour un tir, simple pour une perte de balle.",
        "build_match": "Construit l'index d'un match, ses replays d'actions clés, la page HTML et le fichier Excel.",
    },
    "exercices": [
        "Change `GAME_ID` pour un autre match et lance `build_match(GAME_ID, with_clips=False)` : l'index est prêt en quelques secondes, sans les replays.",
        "Ouvre `index_video.html` et filtre « key actions only » : combien d'actions clés pour chaque équipe ?",
        "Dans `report.match_index` (fichier src/shotvalue/report.py), le seuil d'une passe manquée est `key_gap=0.3` : essaie 0.4 et compte les actions clés.",
    ],
}
