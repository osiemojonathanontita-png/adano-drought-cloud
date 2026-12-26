"""Trains the 7-day drought forecast on real NASA POWER records. Run at build time on Render.

No simulated data. Every accuracy figure is measured here on years, and places,
that the model did not learn from, and saved to metrics.json.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).parent
STOP_AT = time.time() + 360        # give up downloading after 6 minutes
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
# order matters: it must match the live readings used in main.py
PARAMS = ["GWETTOP", "TS", "T2M", "RH2M"]   # surface wetness, surface temp, air temp, humidity
LIMITS = [20, 35]      # soil wetness %: below 20 severe, below 35 moderate (project's own limits)
AHEAD = 7
TRAIN_YEARS, TEST_YEARS = range(2005, 2021), range(2022, 2026)

TRAIN_PLACES = {
    "Garissa": (-0.45, 39.65), "Wajir": (1.75, 40.06), "Mandera": (3.94, 41.86),
    "Habaswein": (1.01, 39.49), "El Wak": (2.81, 40.93), "Dadaab": (0.05, 40.31),
    "Lodwar": (3.12, 35.60), "Marsabit": (2.33, 37.99), "Isiolo": (0.35, 37.58),
    "Kitui": (-1.37, 38.01), "Makueni": (-1.78, 37.63), "Nairobi": (-1.29, 36.82),
    "Nakuru": (-0.30, 36.07), "Eldoret": (0.51, 35.27), "Kisumu": (-0.09, 34.77),
    "Meru": (0.05, 37.65), "Malindi": (-3.22, 40.12), "Narok": (-1.08, 35.87),
}
UNSEEN_PLACES = {   # never used for training: shows how it does on a new farm
    "Modogashe": (0.73, 39.17), "Moyale": (3.53, 39.05), "Machakos": (-1.52, 37.27),
    "Kericho": (-0.37, 35.29), "Voi": (-3.40, 38.56),
}


def fetch(lat, lon):
    q = {"parameters": ",".join(PARAMS), "community": "AG", "latitude": lat, "longitude": lon,
         "start": "20050101", "end": "20251231", "format": "JSON"}
    for attempt in range(3):
        if time.time() > STOP_AT:
            return None
        try:
            r = httpx.get(URL, params=q, timeout=45)
            r.raise_for_status()
            return r.json()["properties"]["parameter"]
        except Exception as e:
            print("  retry:", e, flush=True)
            time.sleep(3 * (attempt + 1))
    return None


def table(series):
    """Daily rows -> features today, class in 7 days, class today, year of the target day."""
    days = sorted(series[PARAMS[0]])
    v = np.array([[series[p].get(d, -999) for p in PARAMS] for d in days], float)
    v[v <= -900] = np.nan
    v[:, 0] *= 100
    dates = [datetime.strptime(d, "%Y%m%d").date() for d in days]
    angle = np.array([2 * np.pi * d.timetuple().tm_yday / 365.25 for d in dates])
    X = np.column_stack([v, np.sin(angle), np.cos(angle)])
    cls = 2 - np.digitize(v[:, 0], LIMITS)          # 0 normal, 1 moderate, 2 severe
    ok = ~np.isnan(X[:-AHEAD]).any(1) & ~np.isnan(v[AHEAD:, 0])
    year = np.array([d.year for d in dates[AHEAD:]])
    return X[:-AHEAD][ok], cls[AHEAD:][ok], cls[:-AHEAD][ok], year[ok]


def collect(places):
    """Downloads several places at a time and reports each one as it arrives."""
    def one(item):
        name, (lat, lon) = item
        series = fetch(lat, lon)
        print(("Downloaded " if series else "Skipped ") + name, flush=True)
        return name, series
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, places.items()))
    return {name: table(series) for name, series in results if series}


def pick(data, years):
    parts = []
    for X, y, today, year in data.values():
        m = np.isin(year, list(years))
        parts.append((X[m], y[m], today[m]))
    return [np.concatenate(p) for p in zip(*parts)]


def pct(a):
    return round(float(np.mean(a)) * 100, 1) if len(a) else None


def score(model, X, y, today):
    p = model.predict(X)
    changed = y != today
    recalls = [np.mean(p[y == c] == c) for c in range(3) if (y == c).any()]
    return {"samples": int(len(y)), "accuracy": pct(p == y),
            "no_change_guess": pct(today == y),       # baseline: "next week will be like today"
            "balanced_accuracy": round(float(np.mean(recalls)) * 100, 1),
            "severe_caught": pct(p[y == 2] == 2),
            "changes_caught": pct(p[changed] == y[changed])}


def main():
    seen, unseen = collect(TRAIN_PLACES), collect(UNSEEN_PLACES)
    if len(seen) < 12 or len(unseen) < 3:
        print("Not enough data downloaded. No model saved; redeploy to try again.")
        return
    Xtr, ytr, _ = pick(seen, TRAIN_YEARS)
    print("Training the model", flush=True)
    model = RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=20,
                                   random_state=42, n_jobs=1).fit(Xtr, ytr)
    metrics = {
        "trained": date.today().isoformat(), "source": "NASA POWER daily records",
        "days_ahead": AHEAD, "train_samples": int(len(ytr)),
        "train_years": f"{TRAIN_YEARS[0]} to {TRAIN_YEARS[-1]}",
        "test_years": f"{TEST_YEARS[0]} to {TEST_YEARS[-1]}",
        "train_places": len(seen), "unseen_places": sorted(unseen),
        "later_years": score(model, *pick(seen, TEST_YEARS)),
        "new_places": score(model, *pick(unseen, TEST_YEARS)),
    }
    joblib.dump(model, BASE / "drought_model.joblib", compress=3)
    (BASE / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:            # never stop the site from deploying
        print("Training failed:", e, file=sys.stderr)
