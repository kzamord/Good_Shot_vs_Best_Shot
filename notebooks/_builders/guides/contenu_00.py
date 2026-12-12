# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Explorer les données brutes : tracking, dynamic events et agrégats saison",
    "objectif": """
Avant toute analyse, il faut **voir** les données telles que SkillCorner les livre. Ce notebook ouvre les trois sources du
jeu de données Liga ACB 2025-26 et montre, pour chacune, **toutes les colonnes** et un échantillon de lignes :

1. le **tracking** : la position de chaque joueur et du ballon, 25 fois par seconde ;
2. les **dynamic events** : une vingtaine de tables d'événements (tirs, passes, picks, closeouts…) par match ;
3. les **agrégats saison** : des statistiques par joueur sur toute la saison (tirs, drives, picks).

Il ne calcule rien de compliqué : c'est une visite guidée, pour savoir où trouver chaque information avant de construire les modèles.
""",
    "entrees": [
        "`opendata-basketball/data/matches.json` : la liste des 10 matchs (date, équipes, score).",
        "`matches/<id>/<id>_game_data.json` : l'effectif d'un match.",
        "`matches/<id>/<id>_tracking_data.jsonl.gz` : le tracking d'un match (≈ 35 Mo compressés).",
        "`matches/<id>/<id>_dynamic_events.json` : les tables d'événements d'un match.",
        "`aggregates/*.csv` : les 3 fichiers d'agrégats saison.",
    ],
    "sorties": ["Rien n'est écrit sur le disque : uniquement des tableaux affichés dans le notebook."],
    "retenir": [
        "Une ligne du fichier de tracking = une image vidéo ; environ la moitié des images sont des temps morts (listes de joueurs vides).",
        "Chaque match a un seul fichier d'événements qui contient une vingtaine de tables ; `shots` et `chances` sont les plus utilisées dans le projet.",
        "Les agrégats saison couvrent 327 matchs (tous les matchs de la saison), le tracking seulement 10 : c'est pour ça qu'on s'en sert pour la réussite saison des joueurs.",
        "Les colonnes des agrégats sont rangées par familles (préfixes `zone_`, `cns_`, `od_`, `cl_`, `cst_`…) : chercher un mot-clé est le moyen le plus rapide de s'y retrouver.",
    ],
    "notions": [
        ("JSON", "format texte de dictionnaires et de listes imbriqués ; Python le lit avec json.loads."),
        ("JSON Lines (.jsonl)", "un objet JSON par ligne : on peut lire le fichier ligne par ligne sans tout charger en mémoire."),
        ("DataFrame", "le tableau de pandas : des lignes, des colonnes nommées, et un index qui identifie chaque ligne."),
        ("Transposer (.T)", "échanger lignes et colonnes ; utile pour lire une table très large (une ligne par colonne)."),
    ],
    "cellules": {
        1: """
Prépare le notebook. Elle importe les bibliothèques (gzip pour lire un fichier compressé, json, pandas) et ajoute le
dossier `src/` au chemin de Python pour pouvoir importer le package du projet (`shotvalue`). Elle règle ensuite
l'affichage de pandas pour montrer **toutes** les colonnes (les agrégats picks en ont environ 680) et des lignes plus
larges. Enfin, elle affiche le dossier des données et la liste des matchs disponibles : si cette ligne plante, c'est
que les données ne sont pas téléchargées.
""",
        2: """
Lit `matches.json` (la liste des 10 matchs) et l'aplatit en tableau avec `pd.json_normalize` : le JSON contient des
objets imbriqués (`home_team: {id, name}`), qui deviennent des colonnes `home_team.id`, `home_team.name`… La dernière
ligne (`matches` seul) affiche le tableau : dans un notebook, la dernière expression d'une cellule est affichée automatiquement.
""",
        3: """
Choisit un match (`GAME_ID`, à changer pour en explorer un autre) et lit son fichier `game_data` : les informations du
match, puis l'effectif des deux équipes. La compréhension de liste `for s in ("homeTeam", "awayTeam")` construit un
tableau par équipe (avec `.assign` pour ajouter le nom de l'équipe et le côté), puis `pd.concat` les empile en un seul
tableau `roster`.
""",
        4: """
Lit le **tracking brut**, sans le charger entièrement : le fichier est parcouru ligne par ligne (`gzip.open` lit le
fichier compressé directement). On saute les 30 000 premières lignes (avant-match), puis on garde les 50 premières
images où des joueurs sont présents (`fr["homePlayers"]` non vide). La dernière ligne affiche la première image au
format JSON, pour voir sa structure : numéro d'image, horloges, puis la liste des joueurs avec `xyz`, vitesse, détection.
""",
        5: """
Met le tracking **à plat** : une ligne par joueur (ou ballon) et par image. Pour chaque image, on recopie les champs
communs (numéro d'image, horloges) dans `base`, puis on ajoute chaque joueur avec ses coordonnées `x`, `y`, `z` sorties
de la liste `xyz`. La syntaxe `{**base, ...}` fusionne deux dictionnaires. Le type `Int64` (avec un I majuscule)
permet une colonne d'entiers qui accepte des valeurs manquantes (le ballon n'a pas de `playerId`).
On affiche les types de colonnes puis les 12 premières lignes.
""",
        6: """
Lit le fichier des **dynamic events** du match : un dictionnaire dont chaque clé est un nom de table (`shots`,
`passes`, `picks`…) et chaque valeur une liste de lignes. La compréhension de dictionnaire transforme chaque liste en
DataFrame. Le tableau affiché donne le nombre de lignes et de colonnes de chaque table : c'est la carte des événements disponibles.
""",
        7: """
Pour chaque table, affiche un titre (avec `Markdown`) et 3 lignes tirées au hasard, **transposées** (`.T`) pour que
chaque colonne devienne une ligne lisible. `random_state=0` fixe le hasard : on retrouve les mêmes lignes à chaque exécution.
""",
        8: """
Zoom sur une seule table : choisis son nom dans `TABLE` (par défaut `shots`) et affiche ses 20 premières lignes, cette
fois non transposées, pour voir plusieurs événements côte à côte.
""",
        9: """
Charge les 3 fichiers d'agrégats saison dans un dictionnaire `AGG` (clés : `shots`, `drives`, `picks`), en nettoyant le
nom de fichier. Pour chacun, elle repère la **famille** de chaque colonne grâce à son préfixe : l'expression régulière
`^([a-z]+)_` capture les lettres avant le premier « _ » (par ex. `zone` dans `zone_mid_range_attempts`). `value_counts`
compte combien de colonnes appartiennent à chaque famille.
""",
        10: """
Choisit un fichier d'agrégats (`AGG_NAME`) et affiche, transposés, les 3 joueurs qui ont joué le plus de matchs. Le
filtre `a.team_name != "total"` retire les lignes « total » (un joueur transféré a une ligne par équipe plus une ligne totale).
""",
        11: """
Petit moteur de recherche de colonnes : affiche, pour chaque fichier d'agrégats, toutes les colonnes qui contiennent le
mot-clé `MOT_CLE`. Change le mot (`contested`, `catch`, `pick`…) pour trouver une statistique sans parcourir 680 colonnes.
""",
    },
    "exercices": [
        "Change `GAME_ID` pour un autre match de la liste et relance tout : les tailles des tables d'événements changent-elles beaucoup d'un match à l'autre ?",
        "Dans la cellule 4, mets `START_AT = 0` : que contiennent les toutes premières images du fichier ?",
        "Dans la cellule 5, calcule la vitesse moyenne de chaque joueur sur les 50 images (`tracking.groupby(\"playerId\").speed.mean()`).",
        "Cherche avec la cellule 11 les colonnes qui contiennent `catch` : quelles statistiques de catch-and-shoot SkillCorner fournit-il ?",
        "Affiche `tables[\"chances\"].outcome.value_counts()` : comment se terminent les actions de ce match ?",
    ],
}
