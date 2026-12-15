"""Check the model against a kitchen scale.

Fill data/weighed.csv with one row per weighed leftover:
    image,dish,served,grams_actual
    data/plates/p01.jpg,rice,rice;dal;roti,42

`served` lists every dish on that plate, separated by semicolons.
Run from the repo root:  python scripts/evaluate.py
Prints per-row estimates and the mean absolute error: the accuracy number for the writeup.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from platewaste.estimate import estimate, load_menu, load_refs  # noqa: E402
from platewaste.segment import FoodSegmenter  # noqa: E402


def main(csv_path: Path = ROOT / "data" / "weighed.csv") -> None:
    truth = pd.read_csv(csv_path)
    menu, refs = load_menu(), load_refs()
    seg = FoodSegmenter()
    cache: dict[str, dict[str, float]] = {}
    out = []
    for row in truth.itertuples():
        if row.image not in cache:
            served = [d.strip() for d in str(row.served).split(";")]
            regions = seg.segment(Image.open(ROOT / row.image), {d: menu[d].get("prompt", d) for d in served})
            cache[row.image] = {r["dish"]: r["grams_left"] for r in estimate(regions, served, menu, refs)}
        est = cache[row.image].get(row.dish, float("nan"))
        out.append({"image": row.image, "dish": row.dish, "actual_g": row.grams_actual, "estimated_g": round(est, 1)})

    res = pd.DataFrame(out)
    res["abs_err_g"] = (res.estimated_g - res.actual_g).abs()
    print(res.to_string(index=False))
    print(f"\nMean absolute error: {res.abs_err_g.mean():.1f} g per dish over {len(res)} weighed leftovers")
    print(f"Total actual {res.actual_g.sum():.0f} g vs estimated {res.estimated_g.sum():.0f} g")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "weighed.csv")
