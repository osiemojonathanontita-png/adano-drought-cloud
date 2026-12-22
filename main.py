"""Adano Farm AI - drought and risk management server."""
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
CONTROL_PIN = os.getenv("CONTROL_PIN", "1234")           # set on Render
EAT = timezone(timedelta(hours=3))
OFFLINE_AFTER_S = 60          # no packet for this long = station offline
MANUAL_LIMIT_S = 15 * 60      # manual pump returns to AUTO after 15 minutes
FARM_LAT = float(os.getenv("FARM_LAT", "-1.4746"))   # used until the GPS gets a fix
FARM_LON = float(os.getenv("FARM_LON", "36.9621"))
last_fix = None               # latest real GPS position from the ESP32

app = FastAPI(title="Adano Farm AI")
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
         "Confirm that water is actually flowing from the pump."]),
}


def assess(soil, soil_t, air_t, hum, lux):
    """Missing weather values fall back to typical figures; missing soil is a fault."""
    soil_t = 25 if soil_t is None else soil_t
    air_t = 25 if air_t is None else air_t
    hum = 55 if hum is None else hum
    lux = 25000 if lux is None else lux
    if soil is None:
        return {"code": 1, "status": "SOIL SENSOR FAULT", "confidence": None,
                "risk_score": None, "irrigation_mins": 0,
                "advice": "The soil moisture probe is not giving a valid reading.",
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
            "irrigation_mins": mins, "advice": advice, "actions": actions}


# ---------- State (held in memory: cleared when Render restarts) ----------
readings = deque(maxlen=1000)
control = {"pump_on": False, "auto_mode": True, "manual_until": 0.0, "sms_alerts": 0}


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


class Command(BaseModel):
    pin: str
    action: str   # "on", "off" or "auto"


def expire_manual():
    if not control["auto_mode"] and time.time() > control["manual_until"]:
        control.update(auto_mode=True, pump_on=False)


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/model")
def model_info():
    return MODEL_TEST


@app.get("/api/ping")
def ping():
    return {"status": "online"}


@app.post("/api/telemetry")
def telemetry(p: Packet, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    ai = assess(p.soil_moisture, p.soil_temp, p.air_temp, p.humidity, p.light_lux)
    expire_manual()
    if control["auto_mode"]:
        soil = p.soil_moisture
        if soil is None or soil >= 45:
            control["pump_on"] = False
        elif ai["code"] == 2 and soil < 35:
            control["pump_on"] = True
        # between 35% and 45% the pump keeps its present state
    if p.sms_sent:
        control["sms_alerts"] += 1
    global last_fix
    if p.gps_fix:
        last_fix = (p.lat, p.lon)
    else:
        p.lat, p.lon = last_fix or (FARM_LAT, FARM_LON)
    now = datetime.now(EAT)
    readings.append({**p.model_dump(exclude={"sms_sent"}), **ai,
                     "pump_on": control["pump_on"], "epoch": now.timestamp(),
                     "time_eat": now.strftime("%Y-%m-%d %H:%M:%S")})
    return {"drought_code": ai["code"], "status": ai["status"],
            "pump_on": control["pump_on"]}


@app.post("/api/simulate")
def simulate(s: Sensors):
    """What-if only. Never changes live data or the pump."""
    return assess(s.soil_moisture, s.soil_temp, s.air_temp, s.humidity, s.light_lux)


@app.post("/api/control")
def set_control(c: Command):
    if c.pin != CONTROL_PIN:
        time.sleep(1)   # slows down PIN guessing
        raise HTTPException(403, "Wrong control PIN")
    if c.action == "auto":
        control.update(auto_mode=True, pump_on=False)
    elif c.action in ("on", "off"):
        control.update(auto_mode=False, pump_on=c.action == "on",
                       manual_until=time.time() + MANUAL_LIMIT_S)
    else:
        raise HTTPException(400, "Unknown action")
    return control


@app.get("/api/dashboard")
def dashboard():
    expire_manual()
    age = time.time() - readings[-1]["epoch"] if readings else None
    left = 0 if control["auto_mode"] else int(control["manual_until"] - time.time())
    return {"readings": list(readings)[-120:], "control": control,
            "manual_seconds_left": max(0, left),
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
                          headers={"User-Agent": "AdanoFarmAI/1.0 (school project)"},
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
        if i:   # simple water balance: rain adds water, evaporation removes it
            soil = min(100.0, max(0.0, soil + 1.5 * x["rain"] - 1.5 * x["et0"]))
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
            "pressure", "light_lux", "risk_score", "status", "pump_on", "lat", "lon", "gps_fix"]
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
