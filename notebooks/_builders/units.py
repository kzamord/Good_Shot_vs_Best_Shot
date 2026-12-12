# -*- coding: utf-8 -*-
"""Affichage en mètres : les données (et tous les calculs) sont en pieds, le texte montre les deux.

Utilisé par les générateurs de notebooks (texte des cellules Markdown) et par les guides Word.
"""
import re

FT = 0.3048          # 1 ft = 0,3048 m


def fmt_m(v):
    m = v * FT
    if m == 0:
        return "0"
    s = f"{m:.2f}" if m < 1 else (f"{m:.1f}" if m < 100 else f"{m:.0f}")
    return s.replace(".", ",")


_N = r"\d+(?:[.,]\d+)?"                                  # 28,5 = virgule décimale (pas d'espace après)
_SEP = r"(?:,\s|\sou\s|\set\s|\sà\s|\s?[-–]\s?)"           # séparateurs de listes / d'intervalles
_ALREADY = r"(?!\s*\(\s*\d)"                              # déjà suivi d'une conversion « (1,2 m) »
_SPEED = re.compile(r"(" + _N + r")\s*ft/s\b" + _ALREADY)
_DIST = re.compile(r"(" + _N + r"(?:" + _SEP + _N + r")*)\s*ft\b(?!/)" + _ALREADY)


def _convert(group, unit):
    out = re.sub(_N, lambda m: "@" + fmt_m(float(m.group(0).replace(",", "."))) + "@", group)
    out = re.sub(r"@,\s", "@ ; ", out)
    out = re.sub(r"\s?[-–]\s?", " à ", out)
    return out.replace("@", "") + " " + unit


def metres_plain(text):
    text = _SPEED.sub(lambda m: f"{m.group(0)} ({_convert(m.group(1), 'm/s')})", text)
    return _DIST.sub(lambda m: f"{m.group(0)} ({_convert(m.group(1), 'm')})", text)


def metres(md):
    """Ajoute la valeur en mètres après chaque distance / vitesse en pieds, hors code (blocs ``` et `inline`)."""
    parts = re.split(r"(```.*?```)", md, flags=re.S)
    for i, part in enumerate(parts):
        if part.startswith("```"):
            continue
        bits = re.split(r"(`[^`]*`)", part)
        parts[i] = "".join(b if b.startswith("`") else metres_plain(b) for b in bits)
    return "".join(parts)
