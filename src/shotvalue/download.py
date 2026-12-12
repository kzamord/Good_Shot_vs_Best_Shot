"""Download the SkillCorner ACB open data (MIT licence) from GitHub.

    shotvalue download              # everything (~400 MB, mostly tracking)
    shotvalue download --games 114243 --no-tracking

Files land in ``paths.DATA_DIR`` with the same layout as a clone of
https://github.com/SkillCorner/opendata-basketball, so a clone works too. The data
is never stored in this repository.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from . import paths

REPO = "SkillCorner/opendata-basketball"
BRANCH = "main"
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/data/"
LFS = f"https://media.githubusercontent.com/media/{REPO}/{BRANCH}/data/"   # tracking files are in Git LFS
TOP_FILES = ["matches.json", "player_id_aliases.csv", "aggregates/acb_shotsaggregates_20252026.csv",
             "aggregates/acb_picksaggregates_20252026.csv", "aggregates/acb_drivesaggregates_20252026.csv"]


def _fetch(url, dest, force=False):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "shotvalue-downloader"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    with open(tmp, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            tmp.unlink()
            raise RuntimeError(f"{url} returned a Git LFS pointer instead of the file")
    tmp.replace(dest)
    return True


def download(data_dir=None, games=None, tracking=True, force=False, verbose=True):
    """Fetch the open data into `data_dir` (default: paths.DATA_DIR). Existing files are kept."""
    data_dir = Path(data_dir or paths.DATA_DIR)
    say = print if verbose else (lambda *a, **k: None)
    for rel in TOP_FILES:
        if _fetch(RAW + rel, data_dir / rel, force):
            say("  ", rel)
    all_games = [m["id"] for m in json.loads((data_dir / "matches.json").read_text(encoding="utf-8"))]
    games = [int(g) for g in games] if games else all_games
    for g in games:
        files = [(RAW, f"{g}_dynamic_events.json"), (RAW, f"{g}_game_data.json")]
        if tracking:
            files.append((LFS, f"{g}_tracking_data.jsonl.gz"))
        for base, name in files:
            rel = f"matches/{g}/{name}"
            if _fetch(base + rel, data_dir / rel, force):
                size = (data_dir / rel).stat().st_size / 1e6
                say(f"   {rel}  ({size:.1f} MB)")
    say(f"SkillCorner data ready in {data_dir} ({len(games)} games)")
    return data_dir


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="shotvalue download", description=__doc__.split(chr(10))[0])
    ap.add_argument("--dir", help="target folder (default: %(default)s)", default=str(paths.DATA_DIR))
    ap.add_argument("--games", nargs="*", type=int, help="only these game ids")
    ap.add_argument("--no-tracking", action="store_true", help="skip the tracking files (events only)")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    a = ap.parse_args(argv)
    download(a.dir, a.games, tracking=not a.no_tracking, force=a.force)


if __name__ == "__main__":
    main(sys.argv[1:])
