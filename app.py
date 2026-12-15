"""CleanTheDamnPlates: Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from platewaste import db, insights
from platewaste.estimate import DATA, estimate, load_menu, load_refs, save_ref

st.set_page_config(page_title="CleanTheDamnPlates", page_icon="🍽️", layout="wide")

MENU = load_menu()
PLATES_DIR = DATA / "plates"
PLATES_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner="Loading the vision models (first run downloads about 1 GB)...")
def get_segmenter():
    from platewaste.segment import FoodSegmenter
    return FoodSegmenter()


def prompts_for(dishes: list[str]) -> dict[str, str]:
    return {d: MENU[d].get("prompt", d) for d in dishes}


def read_image(upload) -> Image.Image | None:
    return Image.open(upload).convert("RGB") if upload is not None else None


st.title("🍽️ CleanTheDamnPlates")
st.caption("Photograph a returned plate. See what was wasted. Cook less of it tomorrow.")

scan_tab, dash_tab, calib_tab = st.tabs(["Scan a plate", "Kitchen dashboard", "Calibrate dishes"])

# ---------------------------------------------------------------- scan
with scan_tab:
    refs = load_refs()
    missing = [d for d in MENU if d not in refs]
    if missing:
        st.info(f"No full-portion reference yet for: {', '.join(missing)}. Add them in **Calibrate dishes**.")

    c1, c2 = st.columns([1, 1])
    with c1:
        served = st.multiselect("Dishes served on this plate", list(MENU), default=[d for d in MENU if d in refs])
        meal = st.selectbox("Meal", ["breakfast", "lunch", "dinner"], index=1)
        src = st.radio("Photo source", ["Upload", "Camera"], horizontal=True)
        upload = st.file_uploader("Plate photo (after the meal)", type=["jpg", "jpeg", "png"]) if src == "Upload" \
            else st.camera_input("Take a photo of the plate")
        image = read_image(upload)

    if image is not None and served:
        from platewaste.segment import overlay
        with st.spinner("Finding food on the plate..."):
            regions = get_segmenter().segment(image, prompts_for(served))
        rows = estimate(regions, served, MENU, refs)
        with c2:
            st.image(overlay(image, regions), caption="What the model sees", use_container_width=True)
        table = pd.DataFrame(rows)
        st.dataframe(
            table.assign(pct_left=lambda t: (t.pct_left * 100).round(0),
                         grams_left=lambda t: t.grams_left.round(0),
                         cost_left=lambda t: t.cost_left.round(1))
                 .rename(columns={"pct_left": "% left", "grams_left": "grams left", "cost_left": "₹ wasted"}),
            hide_index=True, use_container_width=True)
        total = table.grams_left.sum(skipna=True)
        st.metric("Food wasted on this plate", f"{total:.0f} g")
        if st.button("Save scan", type="primary"):
            path = PLATES_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.jpg"
            image.save(path, quality=90)
            scan_id = db.save_scan(rows, meal, str(path.relative_to(DATA.parent)))
            st.success(f"Saved scan #{scan_id}.")

# ---------------------------------------------------------------- dashboard
with dash_tab:
    df = db.load()
    if df.empty:
        st.info("No scans yet. Save a few plates in **Scan a plate**.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        plates = df.scan_id.nunique()
        k1.metric("Plates scanned", plates)
        k2.metric("Food wasted", f"{df.grams_left.sum() / 1000:.2f} kg")
        k3.metric("Waste per plate", f"{df.grams_left.sum() / plates:.0f} g")
        k4.metric("Cost wasted", f"₹{df.cost_left.sum():.0f}")

        st.subheader("Cook less of")
        tips = insights.suggestions(df, MENU)
        for t in tips:
            st.warning(t)
        if not tips:
            st.write("Nothing stands out yet (needs at least 3 plates per dish with 20%+ left).")

        left, right = st.columns(2)
        with left:
            st.subheader("Waste by dish (kg)")
            st.bar_chart(insights.by_dish(df)["kg_wasted"])
        with right:
            st.subheader("Waste per plate by day (g)")
            daily = df.groupby("day").agg(grams=("grams_left", "sum"), plates=("scan_id", "nunique"))
            st.line_chart(daily.grams / daily.plates)

        st.subheader("By dish")
        st.dataframe(insights.by_dish(df).round(2), use_container_width=True)

# ---------------------------------------------------------------- calibrate
with calib_tab:
    st.write("Photograph **one full, untouched portion** of a dish on your usual plate, from your usual camera "
             "height. The app stores how much of the plate it covers; later scans are compared to this.")
    dish = st.selectbox("Dish", list(MENU))
    ref_upload = st.file_uploader("Full-portion photo", type=["jpg", "jpeg", "png"], key="ref")
    ref_img = read_image(ref_upload)
    if ref_img is not None:
        from platewaste.segment import overlay
        with st.spinner("Measuring the full portion..."):
            regions = get_segmenter().segment(ref_img, prompts_for([dish]))
        st.image(overlay(ref_img, regions), use_container_width=True)
        if st.button("Save as reference"):
            try:
                entry = save_ref(dish, regions)
                st.success(f"Saved reference for {dish}: {entry}")
            except ValueError as e:
                st.error(str(e))
    st.json(load_refs())
