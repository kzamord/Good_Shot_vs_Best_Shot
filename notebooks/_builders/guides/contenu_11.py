# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Popovich vs D'Antoni : qu'est-ce qu'un bon tir ?",
    "objectif": """
Ce notebook part de ta trouvaille : deux écoles de pensée sur le « bon tir ».

- **Popovich** : le bon tir est celui qui a le plus de chances de rentrer (« pass up a good shot for a great shot »).
- **D'Antoni** : le bon tir est celui qui rapporte le plus de points en moyenne (des 3 pts et des tirs au cercle, pas de mi-distance).

On regarde les deux à deux échelles :
1. **La saison entière** (327 matchs, agrégats SkillCorner) : réussite contre points par tir, par zone puis par équipe.
2. **Les 10 matchs suivis** : à chaque tir, l'option la plus probable (Popovich) et l'option la plus rentable
   (D'Antoni) parmi « tirer » et « passer à chacun ». Sont-elles les mêmes ? Laquelle le tireur a-t-il prise ? Laquelle a marqué le plus ?
""",
    "entrees": [
        "Les agrégats saison de tirs (`aggregates/acb_shotsaggregates_20252026.csv`).",
        "Les modèles et les options de chaque tir (même calcul qu'au notebook 02), et `cache/decisions.parquet`.",
    ],
    "sorties": [
        "Figures : `figures/16_popovich_vs_dantoni.png` (saison) et `17_profil_popovich_dantoni.png` (profils d'équipe).",
    ],
    "retenir": [
        "Saison : le mi-distance rentre plus souvent que les 3 pts (41 % contre 35-38 %) mais c'est le tir le moins rentable (0,81 pt contre 1,05-1,13).",
        "Toutes les équipes ACB ont déjà adopté le mix « D'Antoni » (59 à 70 % de leurs tirs au cercle ou à 3 pts) : leurs écarts de points par tir viennent de la réussite, pas du choix des zones.",
        "Possession par possession, les deux écoles désignent la même option sur 61 % des tirs ; quand elles divergent, c'est presque toujours un 2 pts sûr contre un 3 pts rentable.",
        "Un tir à la fois le plus sûr et le plus rentable a rapporté 1,41 pt ; quand une passe était meilleure sur les deux plans (43 % des tirs), le tir n'a rapporté que 0,88 pt.",
        "Les profils d'équipe (plutôt Popovich ou plutôt D'Antoni) ne sont pas fiables sur 10 matchs : les marges se chevauchent presque toutes.",
    ],
    "notions": [
        ("Points par tir", "réussite × valeur du tir (2 ou 3) : ce que rapporte un tir en moyenne."),
        ("Probabilité de marquer d'une option", "(1 − risque de perte) × probabilité que le tir rentre."),
        ("Marge à 95 % d'une proportion", "1,96 × racine( p × (1 − p) / n ) : l'incertitude d'un pourcentage mesuré sur n tirs."),
        ("Comparaisons multiples", "avec 17 équipes testées, 1 ou 2 sortiront de la marge par simple hasard : il faut s'en méfier."),
    ],
    "cellules": {
        1: """
Imports et style. On importe aussi les modules du projet nécessaires pour recalculer les options de chaque tir.
""",
        2: """
**La saison par zone.** On lit les agrégats, on retire les lignes « total », puis pour 5 zones on additionne tirs et
paniers de tous les joueurs. On calcule la réussite, les points par tir, et le rang de chaque zone selon les deux
écoles (`rank`).
""",
        3: """
**La figure Popovich / D'Antoni** : réussite en abscisse (l'œil de Popovich), points par tir en ordonnée (l'œil de
D'Antoni). Les deux lignes pointillées sont les tirs à 2 et à 3 pts (points par tir = réussite × 2 ou × 3). La taille
d'un point = le nombre de tirs ; bleu pour les zones à 3 pts, rouge pour celles à 2 pts.
""",
        4: """
**Les équipes jouent-elles « D'Antoni » ?** Par équipe : part des tirs au cercle ou à 3 pts, part à mi-distance,
réussite et points par tir sur la saison, puis les deux corrélations avec les points par tir.
""",
        5: """
**Les options de chaque tir des 10 matchs**, comme au notebook 02 : variables de chaque option, risque de perte,
replacement de la défense, xFG et points attendus. On ajoute `p_marquer` = (1 − risque de perte) × xFG. On ne garde
que les tirs du notebook 02 (pas de tip-in), puis l'option la plus probable (`pop`) et la plus rentable (`dan`) de
chaque tir avec `idxmax`.
""",
        6: """
**Les deux écoles sont-elles d'accord ?** Pour chaque tir : les deux désignent-elles la même option, chacune
désigne-t-elle le tir pris, que gagne-t-on en points (et que perd-on en probabilité) en suivant D'Antoni plutôt que
Popovich. `np.select` classe le choix du tireur en quatre catégories. Le tableau croisé montre, quand elles divergent,
si chaque école proposait un tir à 2 ou à 3 pts.
""",
        7: """
**Ce qu'a fait le tireur, et ce que ça a rapporté** : pour chaque catégorie (les deux, Popovich seulement, D'Antoni
seulement, aucun des deux), le nombre de tirs, la part, la valeur attendue du tir pris et les points réellement
marqués, avec la marge à 95 % (fonction `ci`).
""",
        8: """
**Le profil des équipes** : parmi les tirs où les écoles divergent et où le tireur a pris l'une des deux options, la
part de choix « D'Antoni » de chaque équipe, avec sa marge. Une équipe n'est étiquetée « Popovich » ou « D'Antoni »
que si toute sa marge est d'un côté de 50 %.
""",
        9: """
La figure des profils d'équipe : un point par équipe avec sa barre de marge ; la ligne pointillée marque 50 %.
""",
    },
    "fonctions_locales": {
        "ci": "Marge à 95 % d'une moyenne (1,96 × écart-type / racine du nombre).",
    },
    "exercices": [
        "Dans la cellule 2, ajoute les 3 pts du coin gauche et du coin droit séparément (colonnes `zone_corner_3_left_…`) : un coin est-il plus rentable ?",
        "Dans la cellule 6, calcule la part de désaccord par type de tir (`complexShotType`) : où les deux écoles divergent-elles le plus ?",
        "Refais la cellule 8 au niveau des joueurs (au moins 10 tirs divergents) : un joueur sort-il clairement de la marge ?",
    ],
}
