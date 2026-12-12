import sys, nbformat
from pathlib import Path
NB = Path(__file__).resolve().parents[2]          # the notebooks/ folder
f = next(NB.glob(sys.argv[1] + "_*.ipynb"))
nb = nbformat.read(f, 4); k = 0
for i, c in enumerate(nb.cells):
    if c.cell_type == "code":
        k += 1; print(f"######## CODE {k} (cell {i})"); print(c.source)
    else:
        print(f"-------- MD (cell {i}): " + c.source.strip().splitlines()[0][:110])
