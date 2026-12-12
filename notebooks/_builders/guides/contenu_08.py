# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Le risque de perte de balle sur une passe",
    "objectif": """
Une passe n'est pas gratuite : elle peut être interceptée. Au début du projet, on excluait simplement une passe si un
défenseur était à moins de 2 ft de la ligne de passe (tout ou rien). Ce notebook remplace cette règle par une
**probabilité de perte**, apprise sur les vraies passes des 10 matchs, à partir de la géométrie de la passe : sa
longueur, le défenseur le plus proche de la ligne, le nombre de défenseurs près de la ligne…

Dans le notebook 02, la valeur d'une passe devient alors : `(1 − risque de perte) × points attendus du tir du receveur`.
""",
    "entrees": [
        "Les passes en zone avant, avec leur issue (`TO.pass_moments`), et le tracking au moment de la passe.",
        "La réussite saison des joueurs (pour les variables du receveur).",
    ],
    "sorties": [
        "`models/turnover.joblib` : le modèle de risque de perte, utilisé par les notebooks 02, 05, 09, 10 et l'application.",
        "Figure : `figures/15_risque_de_perte.png` (calibration et effet de la distance du défenseur à la ligne).",
    ],
    "retenir": [
        "3 064 passes dont le receveur visé est retrouvé ; 73 ont été perdues (2,4 %) : les pertes sont rares, donc le modèle reste simple (régression logistique).",
        "AUC 0,79 pour le modèle contre 0,64 pour l'ancienne règle des 2 ft : le modèle classe beaucoup mieux les passes risquées.",
        "Le risque monte quand un défenseur coupe la ligne, et d'autant plus que la passe est longue.",
        "Limite : le modèle apprend sur les passes réellement tentées ; il sous-estime sans doute le risque des passes que personne n'a osé lancer. C'est pour ça que le notebook 02 teste un risque × 2, × 3, × 5.",
    ],
    "notions": [
        ("Régression logistique", "un modèle qui transforme une somme pondérée de variables en probabilité entre 0 et 1 ; simple, stable avec peu de cas positifs."),
        ("AUC", "la probabilité que le modèle donne un risque plus élevé à une passe perdue qu'à une passe réussie tirée au hasard (0,5 = hasard, 1 = parfait)."),
        ("Ligne de passe", "le segment entre le passeur et le receveur ; un défenseur proche de ce segment peut intercepter."),
    ],
    "cellules": {
        1: """
Imports et préparation des données. `pass_moments` liste les passes en zone avant (hors remises en jeu) avec leur issue ;
`pass_features` calcule pour chacune les variables de risque vers le receveur visé (pour une passe perdue, on retrouve
le receveur visé d'après la direction de la passe). La ligne affichée donne le nombre de passes et de pertes.
""",
        2: """
**Ce qui distingue une passe perdue** : la médiane de chaque variable de risque, pour les passes réussies et pour les
passes perdues, côte à côte. Une première lecture, avant tout modèle.
""",
        3: """
**Le modèle contre l'ancienne règle.** On prépare `X` (valeurs manquantes remplacées par la médiane) et `y` (1 = perdue),
puis on fait les prédictions hors échantillon en validation « match laissé de côté ». On compare l'AUC du modèle et de
l'ancienne règle (passe exclue si un défenseur est à moins de 2 ft de la ligne), ainsi que le log loss du modèle par
rapport à un modèle sans information (le taux moyen de perte pour tout le monde).
""",
        4: """
Deux graphiques. À gauche, la **calibration** : par groupes de risque prédit, le taux de perte réellement observé. À
droite, on entraîne le modèle final sur toutes les passes, puis on fait varier la distance du défenseur à la ligne
(de 0 à 10 ft) pour trois longueurs de passe (12, 20, 30 ft), les autres variables restant à leur valeur médiane.
""",
        5: """
Sauvegarde le modèle final avec la liste de ses variables et le nombre de passes et de pertes d'entraînement
(`joblib.dump`), dans `models/turnover.joblib`.
""",
    },
    "exercices": [
        "Dans la cellule 2, ajoute la moyenne en plus de la médiane (`.agg([\"median\", \"mean\"])`) : certaines variables ont-elles des valeurs extrêmes ?",
        "Dans la cellule 4, ajoute une passe de 40 ft au graphique de droite : le risque augmente-t-il encore ?",
        "Teste une autre règle simple dans la cellule 3 (par exemple un défenseur à moins de 3 ft) : son AUC se rapproche-t-elle du modèle ?",
    ],
}
