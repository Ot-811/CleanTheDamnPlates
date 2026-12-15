# CleanTheDamnPlates

Measure plate waste from a photo, and tell the kitchen what to cook less of.

A camera photographs each plate when it comes back. A zero-shot vision pipeline (Grounding DINO finds each dish by name, SAM cuts out its pixels) works out how much of every dish was left. That becomes grams and rupees wasted per dish, logged over time, with a dashboard that suggests smaller portions for the dishes people keep leaving.

Built for the Arbiter Hacks Theme track (waste reduction).

## How it works

1. **Plate photo**: upload or take a photo of the plate after the meal.
2. **Food segmentation**: Grounding DINO is prompted with the dishes served (e.g. "white rice", "yellow lentil curry") plus "plate". SAM turns each box into a pixel mask.
3. **% left**: each dish's share of the plate area is compared with a full-portion reference photo of that dish. Measuring against the plate keeps it stable when the camera moves a little.
4. **Grams wasted**: % left × the dish's standard portion weight from `data/menu.json`.
5. **Scan log**: every scan is saved to SQLite (`data/scans.db`).
6. **Dashboard**: kg and ₹ wasted by dish and day, and "cook less of" suggestions.

## Setup

Needs Python 3.10+. The first run downloads about 1 GB of model weights from Hugging Face.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Runs on CPU (a few seconds per photo). A CUDA GPU is used automatically if present.

## Using it

1. Edit `data/menu.json` with your dishes, their standard portion weight in grams, and a plain-English `prompt` the detector understands.
2. **Calibrate dishes** tab: photograph one full, untouched portion of each dish on your usual plate and save it as the reference.
3. **Scan a plate** tab: photograph plates after meals and save each scan.
4. **Kitchen dashboard** tab: see where the waste is and what to cut.

Tip: keep the camera roughly overhead and at a similar height every time.

## Checking accuracy

Weigh some leftovers on a kitchen scale, list them in `data/weighed.csv`, then run:

```bash
python scripts/evaluate.py
```

It prints the model's estimate next to the scale reading for each dish, and the mean absolute error in grams.

## Demo data

To build the dashboard before real scans exist:

```bash
python scripts/seed_demo.py --db data/demo.db
# Windows PowerShell:  $env:PLATEWASTE_DB="data/demo.db"; streamlit run app.py
# macOS/Linux:         PLATEWASTE_DB=data/demo.db streamlit run app.py
```

These numbers are synthetic and are only for development.

## Project layout

```
app.py                 Streamlit app (scan, dashboard, calibrate)
platewaste/segment.py  Grounding DINO + SAM segmentation, overlay drawing
platewaste/estimate.py % left and grams from masks; menu and reference loading
platewaste/db.py       SQLite scan log
platewaste/insights.py Waste by dish and "cook less of" suggestions
scripts/evaluate.py    Compare estimates with a kitchen scale
scripts/seed_demo.py   Synthetic data for building the dashboard
data/menu.json         Dishes, portion weights, detector prompts, cost per kg
```

## What's next

- Before-and-after photos of the same plate for a more exact % left.
- A fixed webcam at the tray return that scans automatically.
- Fine-tuning the segmenter on labelled plate photos (e.g. FoodSeg103 plus local dishes).
- A multi-site view for catering companies.
