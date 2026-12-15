"""Fill the dashboard with synthetic scans so you can build and style it before real data exists.

Run from the repo root:  python scripts/seed_demo.py --db data/demo.db
Uses a separate database by default, so it never mixes with your real scans.
Do NOT present these numbers as real results.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from platewaste import db  # noqa: E402
from platewaste.estimate import load_menu  # noqa: E402

# How much of each dish tends to come back in this fake cafeteria (mean share left).
TENDENCY = {"rice": 0.30, "dal": 0.10, "roti": 0.15, "sabzi": 0.35, "curd": 0.05, "salad": 0.45}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "demo.db"))
    ap.add_argument("--plates", type=int, default=120)
    args = ap.parse_args()

    menu = load_menu()
    rng = random.Random(7)
    start = datetime.now() - timedelta(days=7)
    for i in range(args.plates):
        ts = start + timedelta(days=i % 7, hours=rng.choice([8, 13, 20]))
        rows = []
        for dish, info in menu.items():
            pct = min(1.0, max(0.0, rng.gauss(TENDENCY.get(dish, 0.2), 0.12)))
            grams = pct * info["portion_g"]
            rows.append({"dish": dish, "pct_left": pct, "grams_left": grams,
                         "cost_left": grams / 1000 * info.get("cost_per_kg", 0)})
        db.save_scan(rows, meal="lunch", ts=ts, path=Path(args.db))
    print(f"Wrote {args.plates} synthetic plates to {args.db}")


if __name__ == "__main__":
    main()
