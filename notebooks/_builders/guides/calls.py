"""List the functions called in each notebook (AST), to build the glossary."""
import ast, glob, json, sys, collections
from pathlib import Path
import nbformat
NB = Path(__file__).resolve().parents[2]          # the notebooks/ folder
MODS = {"pd", "np", "plt", "data", "tracking", "features", "court", "C", "xm", "model", "options", "sq", "sequences",
        "TO", "turnovers", "arrival", "defense", "D", "T", "tactics", "animate", "live", "report", "joblib", "json",
        "gzip", "pipeline", "plots", "io", "nbf", "math", "re", "html", "Path", "sys", "time", "scatter_plot"}
def calls(src):
    out = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                base = f.value
                if isinstance(base, ast.Name) and base.id in MODS:
                    out.append(f"{base.id}.{f.attr}")
                elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id in MODS:
                    out.append(f"{base.value.id}.{base.attr}.{f.attr}")
                else:
                    out.append(f".{f.attr}")
            elif isinstance(f, ast.Name):
                out.append(f.id)
    return out
if __name__ == "__main__":
    allc = collections.Counter(); per = {}
    for f in sorted(NB.glob("*.ipynb")):
        nb = nbformat.read(f, 4)
        cs = collections.Counter()
        for c in nb.cells:
            if c.cell_type == "code":
                cs.update(calls(c.source))
        per[f.stem[:2]] = sorted(cs)
        allc.update(cs)
    print(len(allc), "distinct")
    print(" ".join(sorted(allc)))
