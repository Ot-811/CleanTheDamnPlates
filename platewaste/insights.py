"""Turn the scan log into what the kitchen should do."""
from __future__ import annotations

import pandas as pd


def by_dish(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("dish").agg(
        plates=("scan_id", "nunique"),
        kg_wasted=("grams_left", lambda s: s.sum() / 1000),
        avg_pct_left=("pct_left", "mean"),
        cost_wasted=("cost_left", "sum"),
    )
    return g.sort_values("kg_wasted", ascending=False)


def suggestions(df: pd.DataFrame, menu: dict, min_plates: int = 3, threshold: float = 0.20) -> list[str]:
    """Suggest cutting prep for dishes where, on average, more than `threshold` of a portion comes back.

    The cut is half the average leftover share: conservative, so diners who finish it still get enough.
    """
    out = []
    for dish, row in by_dish(df).iterrows():
        if row.plates < min_plates or row.avg_pct_left < threshold:
            continue
        cut = round(row.avg_pct_left * 50)  # half the leftover share, in %
        new_g = round(menu[dish]["portion_g"] * (1 - cut / 100))
        out.append(
            f"Cook about {cut}% less {dish}: {row.avg_pct_left:.0%} of each portion comes back "
            f"(across {int(row.plates)} plates). Try a {new_g} g portion instead of {menu[dish]['portion_g']} g."
        )
    return out
