"""Download MineLib instances from the public GitHub mirror used by AMPL's notebook. No login needed.

Only 'newman1' was confirmed to exist in the mirror. Other instance names may 404; check
MineLib's own site (see README) for the full library and its terms before redistributing.
"""
import sys
from pathlib import Path
import requests

BASE = "https://raw.githubusercontent.com/ampl/colab.ampl.com/master/authors/eduardosalaz/minelib/data"
EXTS = ["blocks", "prec", "upit", "cpit", "pcpsp"]


def main(names):
    out = Path(__file__).resolve().parents[1] / "data" / "minelib"
    for name in names:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for ext in EXTS:
            r = requests.get(f"{BASE}/{name}/{name}.{ext}", timeout=60)
            if r.status_code != 200:
                print(f"skip {name}.{ext}: HTTP {r.status_code}")
                continue
            (d / f"{name}.{ext}").write_bytes(r.content)
            print(f"ok   {name}.{ext} ({len(r.content)} bytes)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["newman1"])
