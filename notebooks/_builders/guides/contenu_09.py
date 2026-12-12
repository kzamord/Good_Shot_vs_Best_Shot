# -*- coding: utf-8 -*-
CONTENU = {
    "titre": "Le replay « en direct » : la valeur de chaque option, instant après instant",
    "objectif": """
Ce notebook fabrique les **clips de la vidéo de rendu**. Au lieu de juger seulement l'instant du tir, on recalcule la
valeur de chaque option du porteur à chaque instant de l'action : tirer, garder le ballon, passer à chacun de ses
coéquipiers. Le replay montre deux choses côte à côte :

- à gauche, le **terrain** : les attaquants colorés selon la valeur d'une passe vers eux (rouge = faible, bleu = forte), le porteur entouré, les défenseurs en bulles violettes numérotées, le ballon en jaune ;
- à droite, le **panneau des options** du porteur, la meilleure encadrée, qui évolue pendant l'action.

Trois clips sont produits : un bon choix, une passe meilleure ignorée, un tir pris trop tôt. Les textes affichés dans
les vidéos sont en anglais, pour le jury international.
""",
    "entrees": [
        "Les modèles (réussite, fautes, risque de perte) et la courbe « garder le ballon ».",
        "`cache/decisions.parquet` (notebook 02), pour la valeur officielle du tir pris et pour choisir les exemples.",
        "Le tracking des actions choisies.",
    ],
    "sorties": [
        "`figures/replays/en_direct/` : 3 clips en GIF (pour le README) et en MP4 (avec pause), plus une galerie `index.html`.",
    ],
    "retenir": [
        "Clip 1, bon choix : le corner 3 de Benitez, le tir (1,39) était la meilleure option.",
        "Clip 2, passe meilleure : le layup de Daniel Perez valait 0,80 alors qu'une passe au n° 8 (Alex Reyes, seul dans le coin) valait 1,55. Il a marqué quand même : un résultat n'est pas une décision.",
        "Clip 3, trop tôt : garder le ballon valait 0,84 contre 0,37 pour le tir.",
        "Au moment du tir, le replay affiche la même valeur que le verdict (SkillCorner + tireur + lancers francs) ; avant le tir, le « tir » est hypothétique et noté par notre modèle.",
        "Le clip 2 est choisi parmi les tirs où notre modèle ET SkillCorner disent tous les deux qu'une passe valait mieux : on évite un cas extrême où les deux modèles ne sont pas d'accord.",
    ],
    "notions": [
        ("Chronologie des options", "un tableau avec, pour chaque image (une sur deux) et chaque joueur, la valeur de son option à cet instant."),
        ("GIF vs MP4", "le GIF s'affiche partout (README), le MP4 permet la pause et l'avance image par image (vidéo, application)."),
    ],
    "cellules": {
        1: """
Prépare tout ce qu'il faut : les tirs, le sens du terrain, la réussite saison, les trois modèles, la courbe « garder le
ballon » (`continuation_curve`), les décisions du notebook 02 et le nom de chaque joueur.
""",
        2: """
**La fonction `replay_live` et les trois clips.** Pour un tir :
1) elle prend les 8 secondes avant le tir (sans remonter avant le début de la chance) ;
2) `option_timeline` calcule la valeur de chaque option à chaque instant ; au moment du tir, la valeur du tir pris
   est remplacée par la valeur officielle du notebook 02 (`release_value`) ;
3) elle lit les valeurs au dernier instant et en déduit le verdict (passe meilleure, trop tôt ou bon choix, avec le seuil de 0,2 pt) ;
4) `animate_live` fabrique le GIF et le MP4, sauf s'ils existent déjà (`REFAIRE = False`).
Les trois clips : un tir choisi à la main (Benitez), le tir où la passe valait le plus de plus selon les deux modèles,
et le 2e tir le plus « trop tôt ». La galerie HTML les réunit.
""",
        3: """
Affiche un clip MP4 directement dans le notebook, avec les contrôles de lecture : change `CLIP` pour voir les autres.
""",
    },
    "fonctions_locales": {
        "replay_live": "Calcule la chronologie des options d'un tir, en déduit le verdict et fabrique le replay (GIF + MP4).",
    },
    "exercices": [
        "Ajoute un 4e clip au dictionnaire `clips` avec un tir de ton choix (un identifiant `shot-…` vu dans l'application).",
        "Change `seconds_before=8` en 12 pour un replay plus long : voit-on mieux la construction de l'action ?",
        "Dans `replay_live`, change le seuil de 0.2 en 0.1 : le verdict d'un des trois clips change-t-il ?",
    ],
}
