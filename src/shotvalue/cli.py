"""Command line: `shotvalue download`, `shotvalue build`, `shotvalue paths`."""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd, rest = (argv[0], argv[1:]) if argv else ("--help", [])
    if cmd == "download":
        from .download import main as run
    elif cmd == "build":
        from .pipeline import main as run
    elif cmd == "paths":
        from . import paths
        for k in ("HOME", "DATA_DIR", "MODELS_DIR", "CACHE_DIR", "FIGURES_DIR"):
            print(f"{k:12s} {getattr(paths, k)}")
        return
    else:
        print("usage: shotvalue {download,build,paths} [options]\n"
              "  download   fetch the SkillCorner ACB open data from GitHub\n"
              "  build      train the models and score every shot\n"
              "  paths      show where data, models and caches live")
        return
    run(rest)


if __name__ == "__main__":
    main()
