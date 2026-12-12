# -*- coding: utf-8 -*-
"""Guides Word (un par notebook) : objectif, cellule par cellule, fonctions utilisées.

    python notebooks/_builders/guides/build_guides.py          # tous les notebooks
    python notebooks/_builders/guides/build_guides.py 00 03    # seulement ceux-là

Le code de chaque cellule est lu dans le notebook lui-même (toujours à jour) ;
les explications viennent de contenu_XX.py ; le glossaire de glossary.py.
Conversion Markdown -> Word avec pandoc (livré avec Anaconda).
"""
import importlib
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NB_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "guides_notebooks"
sys.path.insert(0, str(HERE))
from calls import calls  # noqa: E402
from glossary import BUILTINS, G, SKIP  # noqa: E402

FAMILY_ORDER = ["Projet (shotvalue)", "pandas", "numpy", "scikit-learn", "matplotlib", "skillcornerviz",
                "Python standard", "Jupyter / IPython", "openpyxl (Excel)"]


def pandoc():
    exe = shutil.which("pandoc") or str(Path(sys.executable).parent / "Library" / "bin" / "pandoc.exe")
    return exe


def md_quote(text):
    """Notebook markdown shown as a quote; its headings become bold lines (keeps the Word outline clean)."""
    lines = []
    for line in text.strip().splitlines():
        m = re.match(r"^(#+)\s*(.*)", line)
        lines.append(f"**{m.group(2)}**" if m else line)
    return "\n".join("> " + l if l.strip() else ">" for l in lines)


FT = 0.3048
UNITES = """**Unités : pieds (ft) → mètres (m).** Les données SkillCorner sont en pieds, donc tout le code calcule en pieds.
Dans ce guide, chaque distance est suivie de sa valeur en mètres. 1 ft = 0,3048 m (environ 30 cm) ; 1 ft/s = 0,3048 m/s.

| Repère | Pieds | Mètres |
|:-------------------------|:------|:------|
| Ligne à 3 pts (arc, FIBA) | 22,15 ft | 6,75 m |
| 3 pts du coin | 21,65 ft | 6,60 m |
| Zone restrictive (demi-cercle sous le panier) | 4,1 ft | 1,25 m |
| Largeur de la raquette | 16,1 ft | 4,90 m |
| Une case de l'échiquier | 5 ft | 1,52 m |
| Défenseur « collé » / « ouvert » (seuils du projet) | 2 ft / 6 ft | 0,61 m / 1,83 m |
| Défenseur en aide (écart à sa place normale) | 4 ft | 1,22 m |
| Portée maximale d'une option de passe | 28,5 ft | 8,69 m |
| Tirs désespérés exclus au-delà de | 35 ft | 10,7 m |
| Vitesse d'une passe | 51 ft/s | 15,6 m/s (56 km/h) |
| Vitesse max d'un défenseur qui ferme | 11 ft/s | 3,4 m/s (12 km/h) |
"""


sys.path.insert(0, str(HERE.parent))
from units import metres as add_metres  # noqa: E402


def local_functions(src):
    return re.findall(r"^def (\w+)\(", src, flags=re.M)


def build(nb_id):
    nb_path = next(NB_DIR.glob(f"{nb_id}_*.ipynb"))
    nb = nbformat.read(nb_path, 4)
    c = importlib.import_module(f"contenu_{nb_id}").CONTENU
    out = [f"---\ntitle: \"Guide du notebook {nb_path.stem}\"\nsubtitle: \"{c['titre']}\"\nlang: fr-FR\ntoc-title: \"Sommaire\"\n---\n"]
    out.append("*Comment lire ce guide : garde le notebook ouvert à côté. Chaque cellule de code est recopiée ici, "
               "suivie de ce qu'elle fait et des fonctions qu'elle utilise. Le glossaire à la fin explique chaque "
               "fonction ; les exercices te proposent de modifier le code pour progresser.*\n")
    out.append("# 1. Objectif du notebook\n\n" + c["objectif"].strip() + "\n")
    out.append("# 2. Ce que le notebook lit et produit\n")
    out.append("**Il lit :**\n\n" + "\n".join(f"- {x}" for x in c["entrees"]) + "\n")
    out.append("**Il produit :**\n\n" + "\n".join(f"- {x}" for x in c["sorties"]) + "\n")
    out.append("# 3. Ce qu'il faut en retenir\n\n" + "\n".join(f"- {x}" for x in c["retenir"]) + "\n")
    if c.get("notions"):
        out.append("# 4. Notions à connaître avant de lire le code\n")
        out.append("@@UNITES@@\n")
        for term, expl in c["notions"]:
            out.append(f"**{term}** — {expl}\n")
    out.append(f"# {5 if c.get('notions') else 4}. Cellule par cellule\n")

    used = OrderedDict()
    locals_ = []
    k = 0
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            out.append("*Texte du notebook :*\n\n" + md_quote(cell.source) + "\n")
            continue
        k += 1
        src = cell.source.rstrip()
        fns = [f for f in dict.fromkeys(calls(src)) if f not in BUILTINS and f not in SKIP]
        loc = local_functions(src)
        locals_ += loc
        for f in fns:
            used.setdefault(f, None)
        out.append(f"## Cellule de code {k}\n")
        out.append("```python\n" + src + "\n```\n")
        expl = c["cellules"].get(k)
        if expl is None:
            raise SystemExit(f"notebook {nb_id} : pas d'explication pour la cellule de code {k}")
        out.append("**Ce que fait cette cellule**\n\n" + expl.strip() + "\n")
        shown = [f for f in fns if f in G or f in loc or f in c.get("fonctions_locales", {})]
        if shown:
            out.append("**Fonctions utilisées :** " + ", ".join(f"`{f}`" for f in shown) + "\n")
    if k != len(c["cellules"]):
        raise SystemExit(f"notebook {nb_id} : {k} cellules de code, {len(c['cellules'])} explications")

    n = 6 if c.get("notions") else 5
    out.append(f"# {n}. Glossaire des fonctions utilisées\n")
    loc_doc = c.get("fonctions_locales", {})
    if loc_doc:
        out.append("**Fonctions écrites dans ce notebook**\n")
        out.append("| Fonction | Ce qu'elle fait |\n|:-------|:--------------------|")
        for f, d in loc_doc.items():
            out.append(f"| `{f}` | {d} |")
        out.append("")
    missing = [f for f in used if f not in G and f not in loc_doc and f not in locals_]
    if missing:
        print(f"  [{nb_id}] sans entrée de glossaire : {missing}")
    for fam in FAMILY_ORDER:
        rows = [(f, G[f][1]) for f in used if f in G and G[f][0] == fam]
        if rows:
            out.append(f"**{fam}**\n")
            out.append("| Fonction | Ce qu'elle fait |\n|:-------|:--------------------|")
            out += [f"| `{f}` | {d} |" for f, d in sorted(rows, key=lambda r: r[0].lstrip('.').lower())]
            out.append("")
    out.append("*Les fonctions de base de Python (print, len, range, zip, enumerate, sorted…) ne sont pas listées.*\n")
    out.append(f"# {n + 1}. Pour progresser\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(c["exercices"], 1)) + "\n")

    OUT_DIR.mkdir(exist_ok=True)
    md_file = OUT_DIR / f".{nb_path.stem}.md"
    md_file.write_text(add_metres("\n".join(out)).replace("@@UNITES@@", UNITES), encoding="utf-8")
    docx = OUT_DIR / f"Guide_{nb_path.stem}.docx"
    tmp = docx.with_name(f".{docx.stem}.tmp.docx")
    cmd = [pandoc(), str(md_file), "-f", "markdown", "-t", "docx", "--toc", "--toc-depth=2",
           "--syntax-highlighting=tango", "-o", str(tmp)]
    ref = HERE / "reference.docx"
    if ref.exists():
        cmd += ["--reference-doc", str(ref)]
    subprocess.run(cmd, check=True)
    try:
        tmp.replace(docx)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        md_file.unlink(missing_ok=True)
        print(f"  NON MIS À JOUR (ouvert dans Word ?) : {docx.name}")
        return None
    md_file.unlink()
    print(f"  {docx.name}  ({k} cellules de code, {len(used)} fonctions)")
    return docx


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted(p.stem.split("_")[1] for p in HERE.glob("contenu_*.py"))
    for i in ids:
        build(i)
