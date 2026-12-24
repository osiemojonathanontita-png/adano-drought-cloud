"""AI Drought and Risk Management System - server."""
import csv
import io
import os
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).parent
API_KEY = os.getenv("API_KEY", "ADANO-ESP32-KEY-2026")   # set on Render
EAT = timezone(timedelta(hours=3))
OFFLINE_AFTER_S = 60          # no packet for this long = station offline
FARM_LAT = float(os.getenv("FARM_LAT", "-1.4746"))   # used until the GPS gets a fix
FARM_LON = float(os.getenv("FARM_LON", "36.9621"))
last_fix = None               # latest real GPS position from the ESP32

app = FastAPI(title="AI Drought and Risk Management System")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


# ---------- AI model ----------
def risk_score(soil, soil_t, air_t, hum, lux):
    """0-100. Soil dryness carries the most weight; weather adds the rest."""
    def clip(x):
        return np.clip(x, 0, 1)
    return (70 * clip((65 - soil) / 55)
            + 8 * clip((air_t - 22) / 14)
            + 7 * clip((soil_t - 20) / 15)
            + 10 * clip((75 - hum) / 55)
            + 5 * clip(lux / 80000))


def train_model():
    """Random Forest trained on SIMULATED readings labelled by risk_score().
    Replace with real field or satellite data when you have it."""
    r = np.random.default_rng(42)
    n = 6000
    X = np.column_stack([r.uniform(0, 100, n), r.uniform(15, 40, n),
                         r.uniform(15, 42, n), r.uniform(10, 95, n),
                         r.uniform(0, 100000, n)])
    y = np.digitize(risk_score(*X.T), [35, 65])   # 0 normal, 1 moderate, 2 severe
    return RandomForestClassifier(n_estimators=60, min_samples_leaf=3,
                                  random_state=42).fit(X, y)


model = train_model()


def test_model():
    """Check the model on simulated readings it did not train on."""
    r = np.random.default_rng(999)
    n = 3000
    X = np.column_stack([r.uniform(0, 100, n), r.uniform(15, 40, n),
                         r.uniform(15, 42, n), r.uniform(10, 95, n),
                         r.uniform(0, 100000, n)])
    y = np.digitize(risk_score(*X.T), [35, 65])
    return {"accuracy": round(float((model.predict(X) == y).mean()) * 100, 1), "samples": n,
            "weights": dict(zip(["Soil moisture", "Soil temperature", "Air temperature",
                                 "Humidity", "Light"],
                                [round(float(v) * 100, 1) for v in model.feature_importances_]))}


MODEL_TEST = test_model()

ADVICE = {
    0: ("NORMAL CONDITIONS", "Soil water and weather are well balanced.",
        ["Water only if soil moisture drops below 45%.",
         "Keep mulch around the root zones to hold moisture.",
         "No emergency watering needed."]),
    1: ("MODERATE DROUGHT RISK", "The soil is losing water faster than is comfortable.",
        ["Irrigate early morning or in the evening.",
         "Check drip lines for leaks and blockages.",
         "Shade young seedlings and save water."]),
    2: ("SEVERE DROUGHT ALERT", "Critical water shortage at the roots. Crops are at risk.",
        ["Irrigate now for the suggested time.",
         "Water the most valuable crops first.",
         "Check afterwards that water reached the roots."]),
}


def explain(values):
    """Why the model decided: swap each input for a comfortable value and measure the change."""
    comfort = [65, 22, 23, 70, 20000]
    names = ["Soil moisture", "Soil temperature", "Air temperature", "Humidity", "Sunlight"]
    units = ["%", " C", " C", "%", " lux"]

    def level(v):
        return float((model.predict_proba(np.array([v]))[0] * model.classes_).sum()) / 2 * 100

    now, out = level(values), []
    for i, name in enumerate(names):
        trial = list(values)
        trial[i] = comfort[i]
        effect = round(now - level(trial))
        out.append({"name": name, "effect": effect,
                    "text": f"{name} is {values[i]:.0f}{units[i]} (comfortable: about {comfort[i]}{units[i]})"})
    return sorted(out, key=lambda x: -x["effect"])


def assess(soil, soil_t, air_t, hum, lux):
    """Missing weather values fall back to typical figures; missing soil is a fault."""
    soil_t = 25 if soil_t is None else soil_t
    air_t = 25 if air_t is None else air_t
    hum = 55 if hum is None else hum
    lux = 25000 if lux is None else lux
    if soil is None:
        return {"code": 1, "status": "SOIL SENSOR FAULT", "confidence": None,
                "risk_score": None, "irrigation_mins": 0,
                "advice": "The soil moisture probe is not giving a valid reading.", "reasons": [],
                "actions": ["Check the probe wiring and power.",
                            "Check the soil by hand before watering."]}
    X = np.array([[soil, soil_t, air_t, hum, lux]])
    probs = model.predict_proba(X)[0]
    code = int(model.classes_[probs.argmax()])
    status, advice, actions = ADVICE[code]
    mins = 0 if soil >= 45 else 15 if soil >= 30 else 30 if soil >= 20 else 45
    return {"code": code, "status": status,
            "confidence": round(float(probs.max()) * 100, 1),
            "risk_score": int(round(float(risk_score(soil, soil_t, air_t, hum, lux)))),
            "irrigation_mins": mins, "advice": advice, "actions": actions,
            "reasons": explain([soil, soil_t, air_t, hum, lux])}


# ---------- State (held in memory: cleared when Render restarts) ----------
readings = deque(maxlen=1000)
stats = {"sms_alerts": 0}


class Sensors(BaseModel):
    soil_moisture: Optional[float] = Field(None, ge=0, le=100)
    soil_temp: Optional[float] = Field(None, ge=-20, le=80)
    air_temp: Optional[float] = Field(None, ge=-20, le=80)
    humidity: Optional[float] = Field(None, ge=0, le=100)
    pressure: Optional[float] = Field(None, ge=300, le=1100)
    light_lux: Optional[float] = Field(None, ge=0, le=200000)


class Packet(Sensors):
    device_id: str = Field(max_length=40)
    lat: float = Field(FARM_LAT, ge=-90, le=90)
    lon: float = Field(FARM_LON, ge=-180, le=180)
    gps_fix: bool = False
    sms_sent: bool = False


# changes whenever the dashboard or server code changes, so open browsers can reload
VERSION = str(hash((BASE / "static" / "index.html").read_bytes() + Path(__file__).read_bytes()))


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/model")
def model_info():
    return MODEL_TEST


@app.get("/api/ping")
def ping():
    return {"status": "online", "version": VERSION}


@app.post("/api/telemetry")
def telemetry(p: Packet, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    ai = assess(p.soil_moisture, p.soil_temp, p.air_temp, p.humidity, p.light_lux)
    if p.sms_sent:
        stats["sms_alerts"] += 1
    global last_fix
    if p.gps_fix:
        last_fix = (p.lat, p.lon)
    else:
        p.lat, p.lon = last_fix or (FARM_LAT, FARM_LON)
    now = datetime.now(EAT)
    readings.append({**p.model_dump(exclude={"sms_sent"}), **ai,
                     "epoch": now.timestamp(),
                     "time_eat": now.strftime("%Y-%m-%d %H:%M:%S")})
    return {"drought_code": ai["code"], "status": ai["status"]}   # advice only, no pump


@app.post("/api/simulate")
def simulate(s: Sensors):
    """What-if only. Never changes live data or the pump."""
    return assess(s.soil_moisture, s.soil_temp, s.air_temp, s.humidity, s.light_lux)


@app.get("/api/dashboard")
def dashboard():
    age = time.time() - readings[-1]["epoch"] if readings else None
    return {"readings": list(readings)[-120:], "sms_alerts": stats["sms_alerts"],
            "age_s": None if age is None else int(age),
            "online": age is not None and age < OFFLINE_AFTER_S}


_forecast = {"at": 0.0, "data": None, "place": None}
_places = {}
_geo = {"tried": 0.0}


def position():
    lat, lon = last_fix or (FARM_LAT, FARM_LON)
    return lat, lon, "GPS" if last_fix else "DEFAULT"


@app.get("/api/location")
def location():
    """Country, region and area for the system's coordinates (OpenStreetMap)."""
    lat, lon, source = position()
    key = (round(lat, 3), round(lon, 3))
    if key not in _places and time.time() - _geo["tried"] > 30:
        _geo["tried"] = time.time()
        try:
            r = httpx.get("https://nominatim.openstreetmap.org/reverse", timeout=10,
                          headers={"User-Agent": "AdanoDroughtSystem/1.0 (school project)"},
                          params={"format": "jsonv2", "lat": key[0], "lon": key[1],
                                  "zoom": 16, "accept-language": "en"})
            r.raise_for_status()
            a = r.json()["address"]
            first = lambda *k: next((a[x] for x in k if a.get(x)), None)
            _places[key] = {
                "country": a.get("country"),
                "region": first("county", "state", "province", "region"),
                "area": ", ".join(dict.fromkeys(v for v in (
                    first("road"), first("neighbourhood", "suburb", "village", "hamlet"),
                    first("town", "city", "municipality", "state_district")) if v)) or None}
        except (httpx.HTTPError, KeyError, ValueError):
            pass
    place = _places.get(key, {"country": None, "region": None, "area": None})
    return {**place, "lat": lat, "lon": lon, "source": source}


@app.get("/api/photos")
def photos():
    """Any pictures placed in static/photos join the slideshow."""
    folder = BASE / "static" / "photos"
    if not folder.is_dir():
        return []
    return sorted("/static/photos/" + f.name for f in folder.iterdir()
                  if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
DAILY = ("weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
         "precipitation_probability_max,relative_humidity_2m_mean,"
         "wind_speed_10m_max,et0_fao_evapotranspiration")


def weather_online():
    """7-day forecast from Open-Meteo (free, no key), cached for one hour."""
    lat, lon, _ = position()
    place = (round(lat, 2), round(lon, 2))
    if place != _forecast["place"]:
        _forecast.update(at=0.0, data=None, place=place)
    if time.time() - _forecast["at"] > 3600:
        try:
            r = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
                "latitude": lat, "longitude": lon, "daily": DAILY,
                "timezone": "Africa/Nairobi", "forecast_days": 7})
            r.raise_for_status()
            d = r.json()["daily"]
            days = [{"date": d["time"][i], "code": d["weather_code"][i],
                     "tmax": d["temperature_2m_max"][i], "tmin": d["temperature_2m_min"][i],
                     "rain": d["precipitation_sum"][i] or 0,
                     "chance": d["precipitation_probability_max"][i],
                     "humidity": d["relative_humidity_2m_mean"][i],
                     "wind": d["wind_speed_10m_max"][i],
                     "et0": d["et0_fao_evapotranspiration"][i] or 0}
                    for i in range(len(d["time"]))]
            _forecast.update(at=time.time(), data=days)
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            if _forecast["data"] is None:
                raise HTTPException(503, "Forecast not available right now")
    return _forecast["data"]


def water_step(soil, rain, et0):
    """Daily soil water estimate (%): rain adds, evaporation removes more slowly as soil dries."""
    return min(100.0, max(0.0, soil + rain - et0 * min(1.0, soil / 50)))


DRY, VERY_DRY = 35, 20        # estimated soil water % for drought stress
_long = {"at": 0.0, "data": None, "place": None}


def long_weather(lat, lon):
    """30 past days and 16 forecast days of rain and evaporation."""
    place = (round(lat, 2), round(lon, 2))
    if place != _long["place"]:
        _long.update(at=0.0, data=None, place=place)
    if time.time() - _long["at"] > 3600:
        try:
            r = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
                "latitude": lat, "longitude": lon, "timezone": "Africa/Nairobi",
                "daily": "precipitation_sum,et0_fao_evapotranspiration",
                "past_days": 30, "forecast_days": 16})
            r.raise_for_status()
            d = r.json()["daily"]
            _long.update(at=time.time(), data=[
                {"date": t, "rain": d["precipitation_sum"][i] or 0,
                 "et0": d["et0_fao_evapotranspiration"][i] or 0}
                for i, t in enumerate(d["time"])])
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            if _long["data"] is None:
                raise HTTPException(503, "Drought outlook not available right now")
    return _long["data"]


def outlook_from(days, today, sensor_soil):
    """When the dry spell starts and how long it lasts within the forecast."""
    i0 = next((i for i, d in enumerate(days) if d["date"] >= today), 0)
    soil = 50.0                       # neutral starting point 30 days ago
    history = []
    for d in days[:i0 + 1]:
        soil = water_step(soil, d["rain"], d["et0"])
        history.append(soil)
    if sensor_soil is not None:
        soil = sensor_soil
    series = [soil]
    for d in days[i0 + 1:]:
        soil = water_step(soil, d["rain"], d["et0"])
        series.append(soil)
    dates = [d["date"] for d in days[i0:]]
    start = next((i for i, v in enumerate(series) if v < DRY), None)
    result = {"dates": dates, "soil": [round(v) for v in series], "start": None,
              "end": None, "days": 0, "ongoing": False, "open_ended": False,
              "severity": "NONE", "days_already": 0,
              "source": "soil sensor" if sensor_soil is not None else "past 30 days of weather",
              "rain_past30": round(sum(d["rain"] for d in days[:i0])),
              "rain_next": round(sum(d["rain"] for d in days[i0:])),
              "horizon": len(dates)}
    if start is None:
        return result
    end = start
    while end + 1 < len(series) and series[end + 1] < DRY:
        end += 1
    already = 0
    if start == 0:
        for v in reversed(history[:-1]):
            if v >= DRY:
                break
            already += 1
    result.update(start=dates[start], end=dates[end], days=end - start + 1,
                  ongoing=start == 0, open_ended=end == len(series) - 1, days_already=already,
                  severity="SEVERE" if min(series[start:end + 1]) < VERY_DRY else "MODERATE")
    return result


@app.get("/api/drought")
def drought():
    lat, lon, source = position()
    last = readings[-1] if readings else None
    soil = last["soil_moisture"] if last and time.time() - last["epoch"] < 6 * 3600 else None
    today = datetime.now(EAT).strftime("%Y-%m-%d")
    days, nasa_days, _ = with_nasa_rain(long_weather(lat, lon), lat, lon, today)
    return {**outlook_from(days, today, soil), "nasa_days": nasa_days,
            "lat": lat, "lon": lon, "location_source": source}


def with_nasa_rain(days, lat, lon, today):
    """Use NASA POWER rain for past days it covers; Open-Meteo for the rest."""
    try:
        sat = satellite_data(lat, lon)
    except HTTPException:
        return days, 0, None
    rain = dict(zip(sat["dates"], sat["rain"]))
    used = 0
    mixed = []
    for d in days:
        if d["date"] < today and d["date"] in rain:
            d = {**d, "rain": rain[d["date"]]}
            used += 1
        mixed.append(d)
    return mixed, used, sat


@app.get("/api/compare")
def compare_sources():
    """The same model and water balance, fed by three different data sources."""
    lat, lon, _ = position()
    today = datetime.now(EAT).strftime("%Y-%m-%d")
    last = readings[-1] if readings else None
    fresh = bool(last) and time.time() - last["epoch"] < 6 * 3600
    try:
        plain = long_weather(lat, lon)
    except HTTPException:
        plain = None
    mixed, _, sat = with_nasa_rain(plain or [], lat, lon, today)
    try:
        now = weather_now()["current"]
    except HTTPException:
        now = None

    def row(name, basis, soil, soil_t, air_t, hum, lux, days, start_soil):
        ai = assess(soil, soil_t, air_t, hum, lux) if soil is not None else None
        when = outlook_from(days, today, start_soil) if days else None
        return {"name": name, "basis": basis, "soil": soil, "air_temp": air_t, "humidity": hum,
                "status": ai and ai["status"], "code": ai and ai["code"],
                "risk": ai and ai["risk_score"],
                "when": when and {k: when[k] for k in
                                  ("start", "days", "ongoing", "open_ended", "severity", "horizon")}}

    rows = []
    if fresh and last["soil_moisture"] is not None:
        rows.append(row("Our sensors", "Latest reading from the field", last["soil_moisture"],
                        last["soil_temp"], last["air_temp"], last["humidity"], last["light_lux"],
                        mixed, last["soil_moisture"]))
    else:
        rows.append(row("Our sensors", "No recent soil reading", None, None, None, None, None, None, None))
    if sat:
        rows.append(row("NASA POWER", f'30-day average to {sat["dates"][-1]}', sat["soil_wetness"],
                        None, sat["air_temp"], sat["humidity"], None, mixed, sat["soil_wetness"]))
    else:
        rows.append(row("NASA POWER", "Not available right now", None, None, None, None, None, None, None))
    if plain and now:
        soil = outlook_from(plain, today, None)["soil"][0]
        rows.append(row("Open-Meteo", "Soil estimated from 30 days of weather", soil, None,
                        now["temperature_2m"], now["relative_humidity_2m"], None, plain, None))
    else:
        rows.append(row("Open-Meteo", "Not available right now", None, None, None, None, None, None, None))
    return {"rows": rows}


_sat = {"at": 0.0, "data": None, "place": None, "failed": 0.0}
POWER = "https://power.larc.nasa.gov/api/temporal/"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def satellite_data(lat, lon):
    """Last 30 available days from NASA POWER, compared with the long-term normal."""
    place = (round(lat, 2), round(lon, 2))
    if place != _sat["place"]:
        _sat.update(at=0.0, data=None, place=place, failed=0.0)
    if time.time() - _sat["at"] > 6 * 3600 and time.time() - _sat["failed"] > 600:
        try:
            today = datetime.now(EAT)
            q = {"community": "AG", "latitude": lat, "longitude": lon, "format": "JSON"}
            r = httpx.get(POWER + "daily/point", timeout=25, params={
                **q, "parameters": "PRECTOTCORR,T2M,RH2M,GWETROOT",
                "start": (today - timedelta(days=50)).strftime("%Y%m%d"),
                "end": today.strftime("%Y%m%d")})
            r.raise_for_status()
            d = r.json()["properties"]["parameter"]
            keys = list(d)
            days = sorted(k for k in d["PRECTOTCORR"]
                          if all(d[p].get(k, -999) > -900 for p in keys))[-30:]
            if not days:
                raise ValueError("no data")
            r2 = httpx.get(POWER + "climatology/point", timeout=25,
                           params={**q, "parameters": "PRECTOTCORR"})
            r2.raise_for_status()
            normal_mm_day = r2.json()["properties"]["parameter"]["PRECTOTCORR"]
            normal = sum(normal_mm_day[MONTHS[int(k[4:6]) - 1]] for k in days)
            rain = sum(d["PRECTOTCORR"][k] for k in days)
            mean = lambda p: sum(d[p][k] for k in days) / len(days)
            _sat.update(at=time.time(), data={
                "dates": [f"{k[:4]}-{k[4:6]}-{k[6:]}" for k in days],
                "rain": [round(d["PRECTOTCORR"][k], 1) for k in days],
                "rain_total": round(rain, 1), "rain_normal": round(normal, 1),
                "percent_of_normal": round(rain / normal * 100) if normal > 1 else None,
                "air_temp": round(mean("T2M"), 1), "humidity": round(mean("RH2M")),
                "soil_wetness": round(mean("GWETROOT") * 100)})
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            _sat["failed"] = time.time()
    if _sat["data"] is None:
        raise HTTPException(503, "Satellite data not available right now")
    return _sat["data"]


@app.get("/api/satellite")
def satellite():
    lat, lon, _ = position()
    sat = dict(satellite_data(lat, lon))
    try:        # the weather model's rain for exactly the same dates
        wanted = set(sat["dates"])
        hit = [x["rain"] for x in long_weather(lat, lon) if x["date"] in wanted]
        sat.update(model_rain=round(sum(hit), 1), model_days=len(hit))
    except HTTPException:
        sat.update(model_rain=None, model_days=0)
    last = readings[-1] if readings else None
    sat["ours"] = None if not last else {
        k: last[k] for k in ("soil_moisture", "air_temp", "humidity", "time_eat")}
    return sat


@app.get("/api/forecast")
def forecast():
    """Online weather plus a rough soil moisture and drought risk estimate per day."""
    days = [dict(x) for x in weather_online()]
    last = readings[-1] if readings else None
    fresh = last and time.time() - last["epoch"] < 6 * 3600
    soil = last["soil_moisture"] if fresh else None
    for i, x in enumerate(days):
        x["soil_est"] = x["risk"] = None
        if soil is None:
            continue
        if i:
            soil = water_step(soil, x["rain"], x["et0"])
        x["soil_est"] = round(soil)
        if x["tmax"] is not None and x["tmin"] is not None and x["humidity"] is not None:
            x["risk"] = int(round(float(risk_score(
                soil, (x["tmax"] + x["tmin"]) / 2, x["tmax"], x["humidity"], 40000))))
    rain = sum(x["rain"] for x in days)
    et0 = sum(x["et0"] for x in days)
    outlook = "HIGH" if rain < 0.3 * et0 else "MEDIUM" if rain < 0.8 * et0 else "LOW"
    return {"days": days, "rain_total": round(rain, 1), "et0_total": round(et0, 1),
            "outlook": outlook, "has_soil": days[0]["soil_est"] is not None,
            "updated": datetime.fromtimestamp(_forecast["at"], EAT).strftime("%d %b %H:%M")}


_now = {"at": 0.0, "data": None, "place": None}


@app.get("/api/weather")
def weather_now():
    """Current conditions, the next 24 hours and simple farm alerts."""
    lat, lon, _ = position()
    place = (round(lat, 2), round(lon, 2))
    if place != _now["place"]:
        _now.update(at=0.0, data=None, place=place)
    if time.time() - _now["at"] > 900:          # refresh every 15 minutes
        try:
            r = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
                "latitude": lat, "longitude": lon, "timezone": "Africa/Nairobi",
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                           "precipitation,weather_code,wind_speed_10m,surface_pressure",
                "hourly": "temperature_2m,precipitation_probability,weather_code",
                "forecast_hours": 24})
            r.raise_for_status()
            j = r.json()
            c, h = j["current"], j["hourly"]
            _now.update(at=time.time(), data={
                "current": c,
                "hours": [{"time": t[11:16], "temp": h["temperature_2m"][i],
                           "chance": h["precipitation_probability"][i],
                           "code": h["weather_code"][i]} for i, t in enumerate(h["time"])]})
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            if _now["data"] is None:
                raise HTTPException(503, "Weather not available right now")
    alerts = []
    try:
        for d in weather_online():
            if d["rain"] >= 20:
                alerts.append(f'{d["date"]}: heavy rain, {d["rain"]} mm. Check drainage.')
            if (d["tmax"] or 0) >= 32:
                alerts.append(f'{d["date"]}: heat, {d["tmax"]} C. Water early or late.')
            if (d["wind"] or 0) >= 35:
                alerts.append(f'{d["date"]}: strong wind. Protect seedlings.')
    except HTTPException:
        alerts = None
    return {**_now["data"], "alerts": alerts, "lat": lat, "lon": lon,
            "updated": datetime.fromtimestamp(_now["at"], EAT).strftime("%H:%M")}


@app.get("/api/export.csv")
def export_csv():
    cols = ["time_eat", "device_id", "soil_moisture", "soil_temp", "air_temp", "humidity",
            "pressure", "light_lux", "risk_score", "status", "lat", "lon", "gps_fix"]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for row in list(readings):
        safe = dict(row)
        if safe["device_id"].startswith(("=", "+", "-", "@")):
            safe["device_id"] = "'" + safe["device_id"]
        w.writerow(safe)
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=adano_readings.csv"})
