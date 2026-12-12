"""Remove local absolute paths from notebook outputs before publishing.

    python notebooks/_builders/strip_local_paths.py            # every notebook of the repo
    python notebooks/_builders/strip_local_paths.py --check    # only report (exit code 1 if paths remain)

The repository root becomes "." and any other home-folder path becomes "~" (e.g. the
Python installation in warnings and tracebacks).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEP = r"[\\/]+"
REPO = re.compile(SEP.join(re.escape(p) for p in ROOT.parts[1:]), re.IGNORECASE)
HOME = re.compile(r"[A-Za-z]:" + SEP + r"Users" + SEP + r"[^\\/\s'\"]+", re.IGNORECASE)
DRIVE = re.compile(r"[A-Za-z]:" + SEP + r"\.")         # "C:\." left once the repo part is replaced


def clean(text):
    text = REPO.sub(".", text)
    text = DRIVE.sub(".", text)
    return HOME.sub("~", text)


def scrub(obj):
    if isinstance(obj, str):
        return clean(obj)
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    return obj


def main(check=False):
    dirty = []
    notebooks = [p for p in ROOT.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
                 and "opendata-basketball" not in p.parts and p.parent.name != "app"]
    for p in notebooks:
        nb = json.loads(p.read_text(encoding="utf-8"))
        before = json.dumps(nb, ensure_ascii=False)
        for c in nb.get("cells", []):
            if "outputs" in c:
                c["outputs"] = scrub(c["outputs"])
        after = json.dumps(nb, ensure_ascii=False)
        if before != after:
            dirty.append(p.relative_to(ROOT))
            if not check:
                p.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(("local paths found in: " if check else "cleaned: ") + (", ".join(map(str, dirty)) or "nothing"))
    return 1 if (check and dirty) else 0


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv))
