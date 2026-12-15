"""Turn segmented regions into % left and grams wasted per dish.

% left = how much of the plate a dish covers now / how much a full portion covers.
Both are measured as a share of the plate's area, so the camera's distance doesn't matter much.
If no plate is found, raw pixel areas are used instead (keep the camera at a fixed height).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid importing torch just to do arithmetic
    from .segment import Region

PLATE_LABEL = "plate"  # must match segment.PLATE_LABEL

DATA = Path(__file__).resolve().parent.parent / "data"
MENU_PATH = DATA / "menu.json"
REF_PATH = DATA / "reference_areas.json"


def load_menu(path: Path = MENU_PATH) -> dict[str, dict]:
    """{dish name: {"portion_g": ..., "cost_per_kg": ...}}"""
    items = json.loads(path.read_text(encoding="utf-8"))["dishes"]
    return {d["name"]: d for d in items}


def load_refs(path: Path = REF_PATH) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_ref(dish: str, regions: list["Region"], path: Path = REF_PATH) -> dict:
    """Store how much of the plate one FULL portion of `dish` covers."""
    refs = load_refs(path)
    entry = _coverage(dish, regions)
    if entry is None:
        raise ValueError(f"'{dish}' was not found in the reference photo")
    refs[dish] = entry
    path.write_text(json.dumps(refs, indent=2), encoding="utf-8")
    return entry


def _coverage(dish: str, regions: list["Region"]) -> dict | None:
    by = {r.label: r for r in regions}
    if dish not in by:
        return None
    plate = by.get(PLATE_LABEL)
    out = {"area_px": by[dish].area}
    if plate is not None and plate.area > 0:
        out["plate_share"] = by[dish].area / plate.area
    return out


def estimate(regions: list["Region"], served: list[str], menu: dict, refs: dict) -> list[dict]:
    """One row per served dish: pct_left (0-1), grams_left, cost_left, and how it was measured."""
    rows = []
    for dish in served:
        info = menu[dish]
        now = _coverage(dish, regions)
        ref = refs.get(dish)
        if now is None:
            pct, method = 0.0, "not detected (assumed eaten)"
        elif ref is None:
            pct, method = float("nan"), "no reference photo yet"
        elif "plate_share" in now and "plate_share" in ref:
            pct, method = now["plate_share"] / ref["plate_share"], "plate share"
        else:
            pct, method = now["area_px"] / ref["area_px"], "pixel area"
        pct = min(max(pct, 0.0), 1.0) if pct == pct else pct  # clamp, keep NaN
        grams = pct * info["portion_g"] if pct == pct else float("nan")
        rows.append({
            "dish": dish,
            "pct_left": pct,
            "grams_left": grams,
            "cost_left": grams / 1000 * info.get("cost_per_kg", 0) if grams == grams else float("nan"),
            "method": method,
        })
    return rows
