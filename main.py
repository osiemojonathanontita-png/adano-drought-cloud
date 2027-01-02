"""AI-Based Environmental Monitoring and Drought Risk Prediction System - server."""
import contextvars
import csv
import io
import json
import os
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

BASE = Path(__file__).parent
API_KEY = os.getenv("API_KEY", "ADANO-ESP32-KEY-2026")   # set on Render
EAT = timezone(timedelta(hours=3))
OFFLINE_AFTER_S = 60          # no packet for this long = station offline
FARM_LAT = float(os.getenv("FARM_LAT", "-1.4746"))   # used until the GPS gets a fix
FARM_LON = float(os.getenv("FARM_LON", "36.9621"))

app = FastAPI(title="AI-Based Environmental Monitoring and Drought Risk Prediction System")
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


# ---------- 7-day forecast, trained on real NASA POWER records by train_real.py ----------
def load_model():
    try:
        return (joblib.load(BASE / "drought_model.joblib"),
                json.loads((BASE / "metrics.json").read_text()))
    except Exception:
        return None, None


model, METRICS = load_model()


def forecast7():
    """Uses the average of the station readings held for the last 24 hours."""
    if model is None:
        return {"ready": False, "why": "The forecast model has not been trained yet."}
    recent = [r for r in list(rd()) if time.time() - r["epoch"] < 86400]
    values, farm, now = [], 0, None
    for key in ("soil_moisture", "soil_temp", "air_temp", "humidity"):
        seen = [r[key] for r in recent if r.get(key) is not None]
        if seen:
            values.append(sum(seen) / len(seen))
            farm += 1
            continue
        if now is None:
            now = {r["key"]: r["value"] for r in current_conditions()}
        if now[key] is None:
            return {"ready": False, "why": "Weather data is not available right now."}
        values.append(now[key])
    inputs = ("our farm sensors" if farm == 4 else
              "our farm sensors and online weather data" if farm else "online weather and satellite data")
    angle = 2 * np.pi * datetime.now(EAT).timetuple().tm_yday / 365.25
    probs = model.predict_proba(np.array([values + [np.sin(angle), np.cos(angle)]]))[0]
    chance = [0.0, 0.0, 0.0]
    for c, p in zip(model.classes_, probs):
        chance[int(c)] = round(float(p) * 100)
    return {"ready": True, "code": int(np.argmax(chance)), "chance": chance,
            "outside": not (-5 <= position()[0] <= 5.5 and 33.5 <= position()[1] <= 42),
            "readings": len(recent), "inputs": inputs}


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
    """Why this level: swap each input for a comfortable value and measure the change."""
    comfort = [65, 22, 23, 70, 20000]
    names = ["Soil moisture", "Soil temperature", "Air temperature", "Humidity", "Sunlight"]
    units = ["%", " C", " C", "%", " lux"]

    def level(v):
        return float(risk_score(*v))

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
    code = int(np.digitize(risk_score(soil, soil_t, air_t, hum, lux), [35, 65]))
    status, advice, actions = ADVICE[code]
    mins = 0 if soil >= 45 else 15 if soil >= 30 else 30 if soil >= 20 else 45
    return {"code": code, "status": status,
            "confidence": None,
            "risk_score": int(round(float(risk_score(soil, soil_t, air_t, hum, lux)))),
            "irrigation_mins": mins, "advice": advice, "actions": actions,
            "reasons": explain([soil, soil_t, air_t, hum, lux])}


# ---------- State (held in memory: cleared when Render restarts) ----------
# ---------- Stations: each ESP32 keeps its own readings and its own GPS position ----------
DEVICES = os.getenv("DEVICES", "ADANO-FARM-01:Our system")


def new_station(name):
    return {"name": name, "readings": deque(maxlen=5000), "fix": None}


stations = {}
for item in DEVICES.split(","):
    device, _, label = item.strip().partition(":")
    if device:
        stations[device] = new_station(label or device)
if not stations:
    stations["ADANO-FARM-01"] = new_station("Main system")

# which station this request is about, and the viewer's position if it was sent
asked = contextvars.ContextVar("asked", default=(None, None))


def is_online(st):
    return bool(st["readings"]) and time.time() - st["readings"][-1]["epoch"] < OFFLINE_AFTER_S


def current_id():
    """The station asked for; otherwise the first one online, in the order declared."""
    want = asked.get()[0]
    if want in stations:
        return want
    return next((k for k, st in list(stations.items()) if is_online(st)), next(iter(stations)))


def rd():
    return stations[current_id()]["readings"]


@app.middleware("http")
async def which_station(request, call_next):
    q, viewer = request.query_params, None
    try:
        lat, lon = float(q["vlat"]), float(q["vlon"])
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            viewer = (lat, lon)
    except (KeyError, ValueError):
        pass
    asked.set((q.get("device"), viewer))
    return await call_next(request)

stats = {"sms_alerts": 0}


LIMITS = {"soil_moisture": (0, 100), "soil_temp": (-20, 80), "air_temp": (-20, 80),
          "humidity": (0, 100), "pressure": (300, 1100), "light_lux": (0, 200000)}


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
    soil_raw: Optional[int] = None
    gps_module: Optional[bool] = None
    gsm_ok: Optional[bool] = None
    wifi_signal: Optional[int] = None
    rejected: list = []

    @model_validator(mode="before")
    @classmethod
    def drop_impossible(cls, data):
        """A broken sensor must not lose the whole packet: blank its value and remember it."""
        if not isinstance(data, dict):
            return data
        data, bad = dict(data), []
        for key, (low, high) in LIMITS.items():
            v = data.get(key)
            if isinstance(v, (int, float)) and not low <= v <= high:
                data[key] = None
                bad.append(key)
        data["rejected"] = bad
        return data


# changes whenever the dashboard or server code changes, so open browsers can reload
VERSION = str(hash((BASE / "static" / "index.html").read_bytes() + Path(__file__).read_bytes()))


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/model")
def model_info():
    return {"metrics": METRICS, "forecast": forecast7()}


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
    if p.device_id not in stations:
        if len(stations) >= 20:
            raise HTTPException(400, "Too many stations")
        stations[p.device_id] = new_station(p.device_id)
    st = stations[p.device_id]
    if p.gps_fix:
        st["fix"] = (p.lat, p.lon)
    else:
        p.lat, p.lon = st["fix"] or (FARM_LAT, FARM_LON)
    now = datetime.now(EAT)
    st["readings"].append({**p.model_dump(exclude={"sms_sent"}), **ai,
                     "epoch": now.timestamp(),
                     "time_eat": now.strftime("%Y-%m-%d %H:%M:%S")})
    return {"drought_code": ai["code"], "status": ai["status"]}   # advice only, no pump


@app.post("/api/simulate")
def simulate(s: Sensors):
    """What-if only. Never changes live data or the pump."""
    return assess(s.soil_moisture, s.soil_temp, s.air_temp, s.humidity, s.light_lux)


# key, reading name, unit, sensor, what to do if it gives nothing
CHECKS = [
    ("soil_moisture", "Soil moisture", "%", "Soil moisture probe", "check the probe wiring"),
    ("soil_temp", "Soil temperature", "\u00b0C", "DS18B20", "check its wiring and 4.7k resistor"),
    ("air_temp", "Air temperature", "\u00b0C", "DHT11", "check the DHT11 wiring"),
    ("humidity", "Humidity", "%", "DHT11", "check the DHT11 wiring"),
    ("pressure", "Air pressure", "hPa", "BMP280", "check the BMP280 I2C wiring"),
    ("light_lux", "Light", "lux", "BH1750", "check the BH1750 I2C wiring"),
]


def station_health(rows):
    """Every reading from the latest packet, each marked ok, check, waiting or fault."""
    if not rows:
        return []
    r, out = rows[-1], []

    def add(name, value, unit, sensor, state="ok", note="Working"):
        out.append({"name": name, "value": value, "unit": unit, "sensor": sensor,
                    "state": state, "note": note})

    hour = datetime.fromtimestamp(r["epoch"], EAT).hour
    for key, name, unit, sensor, fix in CHECKS:
        v, state, note = r.get(key), "ok", "Working"
        if key in r.get("rejected", []):
            state, note = "fault", "Sensor fault: impossible value, " + fix
        elif v is None:
            state, note = "fault", "Sensor fault: no signal, " + fix
        elif key == "soil_moisture" and v in (0, 100):
            state, note = "check", ("Reads 0%: is the probe in the soil and connected?" if v == 0
                                    else "Reads 100%: is the probe in water or shorted?")
        elif key == "soil_moisture" and len(rows) > 1 and rows[-2].get(key) is not None \
                and abs(v - rows[-2][key]) > 30:
            state, note = "check", "Sudden jump: check the probe connection, unless just watered"
        elif key == "light_lux" and v == 0 and 8 <= hour <= 17:
            state, note = "check", "Dark in daytime: is the light sensor covered?"
        add(name, v, unit, sensor, state, note)
    if r.get("soil_raw") is not None:
        add("Soil probe raw signal", r["soil_raw"], "", "Soil moisture probe",
            "ok" if 300 < r["soil_raw"] <= 4095 else "fault",
            "Working" if 300 < r["soil_raw"] <= 4095 else "Sensor fault: signal out of range")
    if r.get("gps_fix"):
        add("GPS position", f'{r["lat"]:.5f}, {r["lon"]:.5f}', "", "GPS module")
    elif r.get("gps_module") is False:
        add("GPS position", None, "", "GPS module", "fault", "Sensor fault: no data, check GPS wiring")
    else:
        add("GPS position", None, "", "GPS module", "wait", "Waiting for satellites: move to open sky")
    if r.get("gsm_ok") is not None:
        add("GSM for SMS", "Ready" if r["gsm_ok"] else None, "", "SIM800C",
            "ok" if r["gsm_ok"] else "fault",
            "Working" if r["gsm_ok"] else "Fault: not answering, check power and wiring")
    if r.get("wifi_signal") is not None:
        weak = r["wifi_signal"] < -80
        add("Wi-Fi signal", r["wifi_signal"], "dBm", "ESP32", "check" if weak else "ok",
            "Weak signal: move closer to the router" if weak else "Working")
    if r.get("risk_score") is not None:
        add("Drought risk score", r["risk_score"], "of 100", "Calculated by the system")
    return out


CHART_KEYS = ["epoch", "time_eat", "risk_score", "soil_raw"] + list(LIMITS)


def chart_history(rows, points=150):
    """The whole stored period thinned to a few points for the charts; the latest is always kept."""
    step = max(1, -(-len(rows) // points))
    return [{k: r.get(k) for k in CHART_KEYS} for r in rows[::-1][::step][::-1]]


# ---------- Current conditions: our sensors first, online data only where they give nothing ----------
def meteo_now(lat, lon):
    def make():
        c = get_json("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto",
            "current": "temperature_2m,relative_humidity_2m,surface_pressure,"
                       "soil_temperature_0cm,soil_moisture_0_to_1cm,shortwave_radiation"}, 8)["current"]
        wet = c.get("soil_moisture_0_to_1cm")
        return {"soil_moisture": None if wet is None else round(wet * 100, 1),
                "soil_temp": c.get("soil_temperature_0cm"), "air_temp": c.get("temperature_2m"),
                "humidity": c.get("relative_humidity_2m"), "pressure": c.get("surface_pressure"),
                "sunlight": c.get("shortwave_radiation")}
    return cached(("meteo-now", lat, lon), 900, make)


def nasa_latest(lat, lon):
    """Newest available NASA POWER day for each value. It runs a few days behind."""
    def make():
        today = datetime.now(EAT).date()
        p = get_json("https://power.larc.nasa.gov/api/temporal/daily/point", {
            "parameters": "GWETTOP,TS,T2M,RH2M,PS", "community": "AG",
            "latitude": lat, "longitude": lon, "format": "JSON",
            "start": (today - timedelta(20)).strftime("%Y%m%d"),
            "end": today.strftime("%Y%m%d")}, 12)["properties"]["parameter"]
        out = {}
        for key, name, scale in (("soil_moisture", "GWETTOP", 100), ("soil_temp", "TS", 1),
                                 ("air_temp", "T2M", 1), ("humidity", "RH2M", 1), ("pressure", "PS", 10)):
            good = [(d, v) for d, v in sorted(p.get(name, {}).items()) if v > -900]
            if good:
                out[key] = (round(good[-1][1] * scale, 1), datetime.strptime(good[-1][0], "%Y%m%d"))
        return out
    return cached(("nasa-latest", lat, lon), 21600, make)


def tried(source, lat, lon):
    try:
        return source(lat, lon)
    except HTTPException:
        return {}


NOW_ROWS = [("soil_moisture", "Soil moisture", "%"), ("soil_temp", "Soil temperature", "\u00b0C"),
            ("air_temp", "Air temperature", "\u00b0C"), ("humidity", "Humidity", "%"),
            ("pressure", "Air pressure", "hPa"), ("light_lux", "Light", "lux")]


def current_conditions():
    """One row per weather value, each naming where it came from."""
    lat, lon, _ = position()
    lat, lon = round(lat, 2), round(lon, 2)
    live = rd()[-1] if is_online(stations[current_id()]) else {}
    rows, meteo, nasa = [], None, None
    for key, name, unit in NOW_ROWS:
        value, source = live.get(key), "Our farm sensor"
        if value is None:
            if meteo is None:
                meteo = tried(meteo_now, lat, lon)
            if key == "light_lux":
                name, unit, value, source = "Sunlight", "W/m\u00b2", meteo.get("sunlight"), "Open-Meteo"
            else:
                value, source = meteo.get(key), "Open-Meteo"
                # soil wetness: NASA first, the same scale the forecast was trained on
                if key == "soil_moisture" or value is None:
                    if nasa is None:
                        nasa = tried(nasa_latest, lat, lon)
                    if key in nasa:
                        value, source = nasa[key][0], f"NASA, {nasa[key][1]:%d %b}"
        rows.append({"key": key, "name": name, "value": value, "unit": unit,
                     "source": source if value is not None else "Not available"})
    return rows


def level_now(rows):
    v = {r["key"]: r["value"] for r in rows}
    if v["soil_moisture"] is None:
        return None
    lux = rd()[-1].get("light_lux") if is_online(stations[current_id()]) else None
    score = assess(v["soil_moisture"], v["soil_temp"], v["air_temp"], v["humidity"], lux)["risk_score"]
    own = next(r for r in rows if r["key"] == "soil_moisture")["source"]
    return {"score": score, "word": ["Normal", "Moderate", "Severe"][int(np.digitize(score, [35, 65]))],
            "source": own}


@app.get("/api/dashboard")
def dashboard():
    now = current_conditions()
    age = time.time() - rd()[-1]["epoch"] if rd() else None
    return {"readings": list(rd())[-120:], "sms_alerts": stats["sms_alerts"],
            "age_s": None if age is None else int(age),
            "online": age is not None and age < OFFLINE_AFTER_S,
            "health": station_health(list(rd())), "history": chart_history(list(rd())), "now": now, "level": level_now(now)}


_forecast = {"at": 0.0, "data": None, "place": None}
_places = {}
_geo = {"tried": 0.0}


def position():
    """Station GPS comes first. The viewer's position counts only when every station is offline."""
    st, viewer = stations[current_id()], asked.get()[1]
    if viewer and not any(is_online(x) for x in list(stations.values())):
        return (*viewer, "VIEWER")
    if st["fix"]:
        return (*st["fix"], "GPS" if is_online(st) else "LAST")
    return FARM_LAT, FARM_LON, "NONE"


def place_name(lat, lon):
    """Country, region and area for a point (OpenStreetMap), at most one look-up per second."""
    key = (round(lat, 3), round(lon, 3))
    if key not in _places and time.time() - _geo["tried"] > 1.1:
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
    return _places.get(key, {"country": None, "region": None, "area": None})


@app.get("/api/location")
def location():
    lat, lon, source = position()
    return {**place_name(lat, lon), "lat": lat, "lon": lon, "source": source}


@app.get("/api/devices")
def devices():
    """Every station, whether it is online and where its own GPS puts it."""
    out = []
    for key, st in list(stations.items()):
        last = st["readings"][-1] if st["readings"] else None
        place = None
        if st["fix"]:
            p = place_name(*st["fix"])
            place = ", ".join(dict.fromkeys(v for v in (p["area"], p["region"], p["country"]) if v)) or None
        out.append({"id": key, "name": st["name"], "online": is_online(st),
                    "age_s": int(time.time() - last["epoch"]) if last else None,
                    "fix": st["fix"], "place": place})
    lat, lon, source = position()
    return {"devices": out, "selected": current_id(), "any_online": any(d["online"] for d in out),
            "position": {"lat": lat, "lon": lon, "source": source}}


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
                "timezone": "auto", "forecast_days": 7})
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
                "latitude": lat, "longitude": lon, "timezone": "auto",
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
    last = rd()[-1] if rd() else None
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
    last = rd()[-1] if rd() else None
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
    last = rd()[-1] if rd() else None
    sat["ours"] = None if not last else {
        k: last[k] for k in ("soil_moisture", "air_temp", "humidity", "time_eat")}
    return sat


@app.get("/api/forecast")
def forecast():
    """Online weather plus a rough soil moisture and drought risk estimate per day."""
    days = [dict(x) for x in weather_online()]
    last = rd()[-1] if rd() else None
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
                "latitude": lat, "longitude": lon, "timezone": "auto",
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
            "pressure", "light_lux", "risk_score", "status", "lat", "lon", "gps_fix",
            "soil_raw", "gsm_ok", "wifi_signal"]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for row in list(rd()):
        safe = dict(row)
        if safe["device_id"].startswith(("=", "+", "-", "@")):
            safe["device_id"] = "'" + safe["device_id"]
        w.writerow(safe)
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=adano_readings.csv"})


# ================= Environmental intelligence: areas, outlook, history, validation, field =================
import json
import math
import re
import threading

from fastapi import Query

LEVELS = ["Normal", "Watch", "Moderate drought", "Severe drought", "Extreme drought"]


def level_of(index):
    """One classification used everywhere. The limits are this project's own choice."""
    return int(np.digitize(index, [30, 45, 65, 80]))


def index_of(soil, air_t, hum, lux=40000):
    return int(round(float(risk_score(soil, air_t, air_t, hum, lux))))


# name, latitude, longitude of Kenyan county headquarters (approximate)
PLACES = [(n, float(a), float(o)) for n, a, o in (s.split(",") for s in (
    "Mombasa,-4.04,39.67;Kwale,-4.17,39.45;Kilifi,-3.63,39.85;Hola,-1.50,40.03;Lamu,-2.27,40.90;"
    "Voi,-3.40,38.56;Garissa,-0.45,39.65;Wajir,1.75,40.06;Mandera,3.94,41.86;Marsabit,2.33,37.99;"
    "Isiolo,0.35,37.58;Meru,0.05,37.65;Chuka,-0.33,37.65;Embu,-0.54,37.46;Kitui,-1.37,38.01;"
    "Machakos,-1.52,37.26;Wote,-1.78,37.63;Nyandarua,-0.27,36.38;Nyeri,-0.42,36.95;Kerugoya,-0.50,37.28;"
    "Muranga,-0.72,37.15;Kiambu,-1.17,36.83;Lodwar,3.12,35.60;Kapenguria,1.24,35.11;Maralal,1.10,36.70;"
    "Kitale,1.02,35.00;Eldoret,0.51,35.27;Iten,0.67,35.51;Kapsabet,0.20,35.10;Kabarnet,0.49,35.74;"
    "Nanyuki,0.01,37.07;Nakuru,-0.30,36.07;Narok,-1.08,35.87;Kajiado,-1.85,36.78;Kericho,-0.37,35.29;"
    "Bomet,-0.78,35.34;Kakamega,0.28,34.75;Vihiga,0.08,34.72;Bungoma,0.57,34.56;Busia,0.46,34.11;"
    "Siaya,0.06,34.29;Kisumu,-0.09,34.77;Homa Bay,-0.53,34.46;Migori,-1.06,34.47;Kisii,-0.68,34.77;"
    "Nyamira,-0.57,34.93;Nairobi,-1.29,36.82").split(";"))]

_cache = {}
_cache_lock = threading.Lock()


def cached(key, ttl, make):
    """Keep good answers; after a failure wait a minute and reuse the old answer if there is one."""
    now = time.time()
    hit = _cache.get(key)
    if hit and (now - hit["at"] < ttl or now - hit["failed"] < 60):
        if hit["data"] is None:
            raise HTTPException(503, "Data source not available right now")
        return hit["data"]
    try:
        data = make()
    except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError, ZeroDivisionError):
        with _cache_lock:
            _cache[key] = {"at": hit["at"] if hit else 0, "failed": now,
                           "data": hit["data"] if hit else None}
        if hit and hit["data"] is not None:
            return hit["data"]
        raise HTTPException(503, "Data source not available right now")
    with _cache_lock:
        if len(_cache) > 150:
            for old in sorted(_cache, key=lambda k: _cache[k]["at"])[:50]:
                _cache.pop(old, None)
        _cache[key] = {"at": now, "failed": 0, "data": data}
    return data


def get_json(url, params, timeout=25):
    r = httpx.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def today_str():
    return datetime.now(EAT).strftime("%Y-%m-%d")


def stamp():
    return datetime.now(EAT).strftime("%Y-%m-%d %H:%M EAT")


def num(v, d=0.0):
    return d if v is None else v


def balance(rain, et0, start=50.0):
    out, soil = [], start
    for r, e in zip(rain, et0):
        soil = water_step(soil, num(r), num(e))
        out.append(soil)
    return out


FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NOW_VARS = ("temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
            "wind_direction_10m,weather_code,soil_moisture_0_to_7cm")


def make_regions(points):
    j = get_json(FORECAST_URL, {
        "latitude": ",".join(str(p[1]) for p in points),
        "longitude": ",".join(str(p[2]) for p in points),
        "daily": "precipitation_sum,et0_fao_evapotranspiration", "current": NOW_VARS,
        "past_days": 30, "forecast_days": 16, "timezone": "auto"}, timeout=40)
    j = j if isinstance(j, list) else [j]
    today, out = today_str(), []
    for (name, lat, lon), x in zip(points, j):
        d, c = x["daily"], x["current"]
        i0 = next((i for i, t in enumerate(d["time"]) if t >= today), 30)
        rain = [num(v) for v in d["precipitation_sum"]]
        et0 = [num(v) for v in d["et0_fao_evapotranspiration"]]
        soil = balance(rain, et0)
        air, hum = num(c["temperature_2m"], 25), num(c["relative_humidity_2m"], 55)
        sm = c.get("soil_moisture_0_to_7cm")
        out.append({
            "name": name, "lat": lat, "lon": lon, "temp": c["temperature_2m"], "hum": c["relative_humidity_2m"],
            "rain_now": c["precipitation"], "wind": c["wind_speed_10m"], "wind_dir": c["wind_direction_10m"],
            "code": c["weather_code"], "soil_model": None if sm is None else round(sm * 100, 1),
            "soil": round(soil[i0]), "rain30": round(sum(rain[:i0])), "rain7": round(sum(rain[i0:i0 + 7])),
            "rain16": round(sum(rain[i0:])), "et30": round(sum(et0[:i0])),
            "f_rain": [round(v, 1) for v in rain[i0:]], "f_et0": [round(v, 1) for v in et0[i0:]],
            "f_soil": [round(v) for v in soil[i0:]],
            "index": index_of(soil[i0], air, hum)})
    for r in out:
        r["level"] = level_of(r["index"])
    return out


@app.get("/api/regions")
def regions():
    lat, lon, source = position()
    pts = [("Our farm", round(lat, 2), round(lon, 2))] + PLACES
    data = cached(("regions", pts[0][1], pts[0][2]), 3600, lambda: {"updated": stamp(), "areas": make_regions(pts)})
    return {**data, "levels": LEVELS, "location_source": source}


@app.get("/api/point")
def point(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    lat, lon = round(lat, 2), round(lon, 2)

    def make():
        j = get_json(FORECAST_URL, {"latitude": lat, "longitude": lon, "timezone": "auto",
                                    "daily": DAILY, "current": NOW_VARS + ",apparent_temperature,surface_pressure",
                                    "forecast_days": 7})
        d = j["daily"]
        keys = {"code": "weather_code", "tmax": "temperature_2m_max", "tmin": "temperature_2m_min",
                "rain": "precipitation_sum", "chance": "precipitation_probability_max",
                "humidity": "relative_humidity_2m_mean", "wind": "wind_speed_10m_max",
                "et0": "et0_fao_evapotranspiration"}
        days = [{"date": t, **{k: d[v][i] for k, v in keys.items()}} for i, t in enumerate(d["time"])]
        return {"current": j["current"], "days": days, "updated": stamp()}
    return cached(("point", lat, lon), 900, make)


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def archive(lat, lon, start, end, soil=False):
    """Daily rain, temperature and evaporation from the ERA5 based archive."""
    def make():
        p = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
             "timezone": "auto",
             "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,et0_fao_evapotranspiration"}
        if soil:
            p["hourly"] = "soil_moisture_0_to_7cm"
        j = get_json(ARCHIVE_URL, p, timeout=45)
        d = j["daily"]
        keep = [i for i, v in enumerate(d["precipitation_sum"]) if v is not None]
        out = {"date": [d["time"][i] for i in keep]}
        for k, v in (("rain", "precipitation_sum"), ("tmax", "temperature_2m_max"),
                     ("tmin", "temperature_2m_min"), ("et0", "et0_fao_evapotranspiration")):
            out[k] = [d[v][i] for i in keep]
        if soil:
            h = j["hourly"]["soil_moisture_0_to_7cm"]
            vals = []
            for i in keep:
                day = [x for x in h[i * 24:i * 24 + 24] if x is not None]
                vals.append(round(sum(day) / len(day) * 100, 1) if day else None)
            out["soil_model"] = vals
        return out
    return cached(("arch", lat, lon, start, end, soil), 12 * 3600, make)


def shift(date, days):
    return (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


@app.get("/api/history")
def history(start: str, end: str, lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    try:
        a, b = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(422, "Dates must look like 2025-01-31")
    last = datetime.strptime(shift(today_str(), -6), "%Y-%m-%d")
    b = min(b, last)
    a = max(a, datetime(1990, 1, 1), b - timedelta(days=3660))
    if a >= b:
        raise HTTPException(422, "Choose a start date before the end date")
    d = archive(round(lat, 2), round(lon, 2), a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), soil=True)
    return {**d, "soil_balance": [round(v) for v in balance(d["rain"], d["et0"])],
            "source": "Open-Meteo historical weather, ERA5 based"}


ENSEMBLES = ("gfs_seamless", "ncep_gefs_seamless", "icon_seamless", "dwd_icon_seamless_eps")


def ensemble(lat, lon):
    def make():
        for model_name in ENSEMBLES:
            try:
                d = get_json("https://ensemble-api.open-meteo.com/v1/ensemble", {
                    "latitude": lat, "longitude": lon, "models": model_name, "forecast_days": 16,
                    "daily": "precipitation_sum,et0_fao_evapotranspiration", "timezone": "auto"}, 40)["daily"]
            except (httpx.HTTPError, KeyError, ValueError):
                continue
            members = []
            for key in d:
                if key.startswith("precipitation_sum") and any(v is not None for v in d[key]):
                    et = d.get(key.replace("precipitation_sum", "et0_fao_evapotranspiration"))
                    members.append((d[key], et if et and any(v is not None for v in et) else None))
            if len(members) >= 5:
                return {"model": model_name, "date": d["time"], "members": members}
        raise ValueError("no ensemble")
    return cached(("ens", lat, lon), 3 * 3600, make)


@app.get("/api/outlook")
def area_outlook(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Probability, deficit and longer outlook for one place. Each part may be unavailable on its own."""
    lat, lon = round(lat, 2), round(lon, 2)
    today, out = today_str(), {"lat": lat, "lon": lon, "short": None, "long": None, "deficit": None}
    flat, flon, _ = position()
    last = rd()[-1] if rd() else None
    ours = (abs(flat - lat) < .05 and abs(flon - lon) < .05 and last and last["soil_moisture"] is not None
            and time.time() - last["epoch"] < 6 * 3600)
    try:
        days = long_weather_at(lat, lon)
    except HTTPException:
        return {**out, "soil_now": None}
    i0 = next((i for i, d in enumerate(days) if d["date"] >= today), 30)
    soil0 = last["soil_moisture"] if ours else balance([d["rain"] for d in days[:i0 + 1]],
                                                       [d["et0"] for d in days[:i0 + 1]])[-1]
    out.update(soil_now=round(soil0), soil_source="farm sensor" if ours else "estimated from 30 days of weather",
               updated=stamp())
    try:
        e = ensemble(lat, lon)
        fallback = [d["et0"] for d in days[i0:]]
        paths = []
        for rain, et in e["members"]:
            soil, path = soil0, []
            for i, r in enumerate(rain):
                ev = et[i] if et and et[i] is not None else fallback[min(i, len(fallback) - 1)]
                soil = water_step(soil, num(r), ev) if i else soil0
                path.append(soil)
            paths.append(path)
        a = np.array(paths)
        prob = lambda day, limit: round(float((a[:, min(day, a.shape[1] - 1)] < limit).mean()) * 100)
        out["short"] = {"model": e["model"], "members": len(paths), "date": e["date"],
                        "p7": prob(6, DRY), "p14": prob(13, DRY), "p7_severe": prob(6, VERY_DRY),
                        "p14_severe": prob(13, VERY_DRY),
                        "median": [round(float(v)) for v in np.median(a, axis=0)],
                        "low": [round(float(v)) for v in np.percentile(a, 10, axis=0)],
                        "high": [round(float(v)) for v in np.percentile(a, 90, axis=0)]}
    except HTTPException:
        pass
    try:
        end = shift(today, -7)
        year = int(today[:4])
        h = archive(lat, lon, f"{year - 10}-01-01", end)
        at = {d: i for i, d in enumerate(h["date"])}
        md = today[4:] if today[4:] != "-02-29" else "-02-28"
        horizons = {30: [], 60: [], 90: []}
        rains = {30: [], 60: [], 90: []}
        past = {30: [], 90: []}
        for y in range(year - 10, year):
            i = at.get(f"{y}{md}")
            if i is None:
                continue
            if i + 90 < len(h["date"]):
                path = balance(h["rain"][i:i + 90], h["et0"][i:i + 90], soil0)
                for n in horizons:
                    horizons[n].append(path[n - 1])
                    rains[n].append(sum(h["rain"][i:i + n]))
            for n in past:
                if i - n >= 0:
                    past[n].append(sum(h["rain"][i - n:i]))
        if horizons[90]:
            out["long"] = {"years": len(horizons[90]), "horizons": [
                {"days": n, "p_drought": round(sum(v < DRY for v in horizons[n]) / len(horizons[n]) * 100),
                 "typical_rain": round(float(np.median(rains[n])))} for n in horizons],
                "season_rain120": round(float(np.median(rains[90])) * 4 / 3)}
        recent = archive_recent(lat, lon)
        deficit = {}
        for n in past:
            if past[n] and recent:
                now_rain = sum(d for d in recent[-n:])
                normal = sum(past[n]) / len(past[n])
                deficit[str(n)] = {"rain": round(now_rain), "normal": round(normal),
                                   "percent": round(now_rain / normal * 100) if normal > 5 else None}
        out["deficit"] = deficit or None
    except HTTPException:
        pass
    return out


def archive_recent(lat, lon):
    """Daily rain for the last 92 days from the forecast service."""
    def make():
        d = get_json(FORECAST_URL, {"latitude": lat, "longitude": lon, "past_days": 92, "forecast_days": 1,
                                    "daily": "precipitation_sum", "timezone": "auto"})["daily"]
        return [num(v) for v in d["precipitation_sum"][:-1]]
    return cached(("recent", lat, lon), 6 * 3600, make)


def long_weather_at(lat, lon):
    def make():
        d = get_json(FORECAST_URL, {"latitude": lat, "longitude": lon, "timezone": "auto",
                                    "daily": "precipitation_sum,et0_fao_evapotranspiration",
                                    "past_days": 30, "forecast_days": 16})["daily"]
        return [{"date": t, "rain": num(d["precipitation_sum"][i]), "et0": num(d["et0_fao_evapotranspiration"][i])}
                for i, t in enumerate(d["time"])]
    return cached(("long", lat, lon), 3600, make)


MODIS = "https://modis.ornl.gov/rst/api/v1/MOD13Q1/subset"


@app.get("/api/vegetation")
def vegetation(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Vegetation greenness (NDVI) measured by the NASA MODIS satellite, 16 day composites."""
    lat, lon = round(lat, 3), round(lon, 3)

    def make():
        now = datetime.now(EAT)
        codes = [(y, d) for y in range(now.year - 3, now.year + 1) for d in range(1, 366, 16)
                 if datetime(y, 1, 1) + timedelta(days=d - 1) <= now.replace(tzinfo=None)]
        codes = codes[-70:]
        rows = []
        for k in range(0, len(codes), 10):
            chunk = codes[k:k + 10]
            r = httpx.get(MODIS, timeout=30, headers={"Accept": "application/json"}, params={
                "latitude": lat, "longitude": lon, "band": "250m_16_days_NDVI",
                "startDate": "A%d%03d" % chunk[0], "endDate": "A%d%03d" % chunk[-1],
                "kmAboveBelow": 0, "kmLeftRight": 0})
            if r.status_code != 200:
                continue
            for s in r.json().get("subset", []):
                v = s["data"][0]
                if v > -2000:
                    code = s["modis_date"]
                    day = datetime(int(code[1:5]), 1, 1) + timedelta(days=int(code[5:]) - 1)
                    rows.append({"date": day.strftime("%Y-%m-%d"), "doy": int(code[5:]), "ndvi": round(v * 0.0001, 3)})
        if not rows:
            raise ValueError("no vegetation data")
        latest = rows[-1]
        same = [x["ndvi"] for x in rows[:-1] if x["doy"] == latest["doy"]]
        normal = round(sum(same) / len(same), 3) if same else None
        return {"series": rows, "latest": latest, "normal": normal, "years_compared": len(same),
                "source": "NASA MODIS MOD13Q1, ORNL DAAC"}
    return cached(("veg", lat, lon), 24 * 3600, make)


def scores(pred, obs):
    pairs = [(p, o) for p, o in zip(pred, obs) if p is not None and o is not None]
    if len(pairs) < 10:
        return None
    a = np.array(pairs, dtype=float)
    e = a[:, 0] - a[:, 1]
    return {"n": len(pairs), "mae": round(float(np.abs(e).mean()), 2), "rmse": round(float(np.sqrt((e ** 2).mean())), 2),
            "bias": round(float(e.mean()), 2)}


def corr(x, y):
    pairs = [(p, o) for p, o in zip(x, y) if p is not None and o is not None]
    if len(pairs) < 30:
        return None
    a = np.array(pairs, dtype=float)
    if a[:, 0].std() == 0 or a[:, 1].std() == 0:
        return None
    return round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 2)


def power_daily(lat, lon, start, end):
    def make():
        d = get_json(POWER + "daily/point", {
            "community": "AG", "latitude": lat, "longitude": lon, "format": "JSON",
            "parameters": "PRECTOTCORR,T2M,GWETROOT",
            "start": start.replace("-", ""), "end": end.replace("-", "")}, 45)["properties"]["parameter"]
        out = {}
        for name, key in (("rain", "PRECTOTCORR"), ("temp", "T2M"), ("wet", "GWETROOT")):
            out[name] = {f"{k[:4]}-{k[4:6]}-{k[6:]}": v for k, v in d[key].items() if v > -900}
        return out
    return cached(("power", lat, lon, start, end), 12 * 3600, make)


@app.get("/api/validation")
def validation(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Scores calculated from past data. A part with no data stays empty."""
    lat, lon = round(lat, 2), round(lon, 2)
    today = today_str()
    out = {"forecast": None, "soil": None, "ahead": None, "ground": None, "updated": stamp()}
    try:        # forecasts issued 1, 3 and 5 days earlier against NASA observations
        def make():
            names = [f"{v}_previous_day{n}" for v in ("temperature_2m", "precipitation") for n in (1, 3, 5)]
            return get_json("https://previous-runs-api.open-meteo.com/v1/forecast", {
                "latitude": lat, "longitude": lon, "hourly": ",".join(names), "past_days": 92,
                "forecast_days": 1, "timezone": "auto"}, 45)["hourly"]
        h = cached(("prev", lat, lon), 12 * 3600, make)
        dates = [h["time"][i][:10] for i in range(0, len(h["time"]), 24)]

        def daily(key, total):
            vals = []
            for i in range(0, len(h["time"]), 24):
                day = [x for x in h[key][i:i + 24] if x is not None]
                vals.append(round(sum(day) if total else sum(day) / len(day), 2) if len(day) >= 20 else None)
            return vals
        obs = power_daily(lat, lon, dates[0], today)
        o_t = [obs["temp"].get(d) for d in dates]
        o_r = [obs["rain"].get(d) for d in dates]
        leads = []
        for n in (1, 3, 5):
            t = daily(f"temperature_2m_previous_day{n}", False)
            r = daily(f"precipitation_previous_day{n}", True)
            wet = [(p >= 1) == (o >= 1) for p, o in zip(r, o_r) if p is not None and o is not None]
            leads.append({"lead": n, "temp": scores(t, o_t), "rain": scores(r, o_r),
                          "rain_day_match": round(sum(wet) / len(wet) * 100) if len(wet) >= 10 else None,
                          "temp_series": t, "rain_series": r})
        out["forecast"] = {"date": dates, "obs_temp": o_t, "obs_rain": o_r, "leads": leads}
    except HTTPException:
        pass
    try:        # our water balance against two independent soil estimates, and a 7 day ahead hindcast
        year = int(today[:4])
        end = shift(today, -7)
        h = archive(lat, lon, f"{year - 6}-01-01", end, soil=True)
        bal = balance(h["rain"], h["et0"])
        n = len(bal)
        i0 = max(0, n - 365)
        try:
            wet = power_daily(lat, lon, h["date"][i0], h["date"][-1])["wet"]
        except HTTPException:
            wet = {}
        nasa = [None if wet.get(d) is None else round(wet[d] * 100) for d in h["date"][i0:]]
        out["soil"] = {"date": h["date"][i0:], "ours": [round(v) for v in bal[i0:]],
                       "era5": h["soil_model"][i0:], "nasa": nasa,
                       "r_era5": corr(bal[i0:], h["soil_model"][i0:]), "r_nasa": corr(bal[i0:], nasa)}
        by_day = {}
        for i in range(n - 365):
            by_day.setdefault(h["date"][i][5:], []).append(i)
        dates, truth, model_p, persist = [], [], [], []
        for t in range(i0, n - 7):
            soil = bal[t]
            for k in range(1, 8):
                same = by_day.get(h["date"][t + k][5:])
                if not same:
                    break
                soil = water_step(soil, sum(h["rain"][i] for i in same) / len(same),
                                  sum(num(h["et0"][i]) for i in same) / len(same))
            else:
                dates.append(h["date"][t + 7])
                truth.append(bal[t + 7])
                model_p.append(soil)
                persist.append(bal[t])

        def rate(pred):
            tp = sum(p < DRY and o < DRY for p, o in zip(pred, truth))
            fp = sum(p < DRY and o >= DRY for p, o in zip(pred, truth))
            fn = sum(p >= DRY and o < DRY for p, o in zip(pred, truth))
            tn = len(truth) - tp - fp - fn
            return {**(scores(pred, truth) or {}), "hit": tp, "false_alarm": fp, "missed": fn, "correct_clear": tn,
                    "accuracy": round((tp + tn) / len(truth) * 100, 1)}
        if len(truth) > 30:
            out["ahead"] = {"date": dates, "truth": [round(v) for v in truth], "pred": [round(v) for v in model_p],
                            "model": rate(model_p), "persistence": rate(persist)}
    except HTTPException:
        pass
    try:        # our own station against the weather model for the same hours
        flat, flon, _ = position()
        rows = list(rd())
        if rows and abs(flat - lat) < .05 and abs(flon - lon) < .05:
            def make():
                return get_json(FORECAST_URL, {"latitude": lat, "longitude": lon, "past_days": 2, "forecast_days": 1,
                                               "hourly": "temperature_2m,relative_humidity_2m,soil_moisture_0_to_7cm",
                                               "timezone": "auto"})["hourly"]
            h = cached(("ground", lat, lon), 3600, make)
            at = {t: i for i, t in enumerate(h["time"])}
            hours = {}
            for r in rows:
                hours.setdefault(r["time_eat"][:10] + "T" + r["time_eat"][11:13] + ":00", []).append(r)
            table = []
            for t, group in sorted(hours.items()):
                if t not in at:
                    continue
                mean = lambda k: (lambda v: round(sum(v) / len(v), 1) if v else None)(
                    [g[k] for g in group if g[k] is not None])
                table.append({"time": t, "temp": mean("air_temp"), "hum": mean("humidity"),
                              "model_temp": h["temperature_2m"][at[t]], "model_hum": h["relative_humidity_2m"][at[t]],
                              "soil": mean("soil_moisture"), "model_soil": (lambda v: None if v is None else round(v * 100, 1))(
                                  h.get("soil_moisture_0_to_7cm", [None] * len(h["time"]))[at[t]])})
            if table:
                diff = lambda a, b: (lambda v: round(sum(v) / len(v), 1) if v else None)(
                    [abs(x[a] - x[b]) for x in table if x[a] is not None and x[b] is not None])
                out["ground"] = {"rows": table[-48:], "temp_diff": diff("temp", "model_temp"),
                                 "hum_diff": diff("hum", "model_hum")}
    except HTTPException:
        pass
    return out


# ---------- Field reports and SMS (kept in a file; Render's free plan clears it on restart) ----------
REPORTS_FILE = BASE / "reports.json"
CATEGORIES = ["Water shortage", "Rainfall", "Soil condition", "Vegetation", "Agriculture", "Livestock", "Drought", "Other"]
WORDS = {"Water shortage": "water maji borehole well tank river dry tap", "Rainfall": "rain mvua rainfall shower flood",
         "Soil condition": "soil udongo ground crack", "Vegetation": "grass pasture tree leaves vegetation",
         "Agriculture": "crop maize mahindi beans farm seed harvest", "Livestock": "cow goat sheep cattle ng'ombe mbuzi animal",
         "Drought": "drought ukame"}
report_lock = threading.Lock()
try:
    reports = json.loads(REPORTS_FILE.read_text())
except (OSError, ValueError):
    reports = []


class Report(BaseModel):
    category: str = Field(max_length=30)
    severity: str = Field(pattern="^(info|concern|urgent)$")
    text: str = Field(min_length=1, max_length=400)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    place: str = Field("", max_length=60)
    rain_mm: Optional[float] = Field(None, ge=0, le=1000)
    water: str = Field("", max_length=30)
    soil: str = Field("", max_length=30)
    vegetation: str = Field("", max_length=30)


class Sms(BaseModel):
    sender: str = Field(max_length=20)
    text: str = Field(min_length=1, max_length=400)


def save_report(row):
    with report_lock:
        row["id"] = int(time.time() * 1000)
        row["time"] = datetime.now(EAT).strftime("%Y-%m-%d %H:%M")
        reports.append(row)
        del reports[:-500]
        try:
            REPORTS_FILE.write_text(json.dumps(reports))
        except OSError:
            pass
    return row


@app.get("/api/reports")
def get_reports():
    return {"reports": reports, "categories": CATEGORIES}


@app.post("/api/reports")
def add_report(r: Report, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(401, "Wrong access code")
    return save_report({**r.model_dump(), "source": "field log"})


@app.post("/api/sms")
def add_sms(s: Sms, x_api_key: str = Header(None)):
    """For the GSM module or an SMS gateway to forward messages it receives."""
    if x_api_key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    low = s.text.lower()
    tokens = set(re.findall(r"[a-z']+", low))
    hits = {c: len(tokens & set(w.split())) for c, w in WORDS.items()}
    category = max(hits, key=hits.get) if any(hits.values()) else "Other"
    urgent = tokens & {"urgent", "help", "dharura", "dying", "emergency", "haraka", "no"}
    concern = tokens & {"dry", "drought", "ukame", "shortage", "little", "low"}
    lat, lon, _ = position()
    hidden = "***" + s.sender[-3:]          # never show a full phone number on the dashboard
    return save_report({"category": category, "severity": "urgent" if urgent else "concern" if concern else "info",
                        "text": s.text, "lat": lat, "lon": lon, "place": "Reported by SMS, location assumed at farm",
                        "source": "SMS " + hidden})


# ---------- Warning history ----------
warnings_log = []
_warned = {}


@app.get("/api/warnings")
def warning_list():
    """Current level for the farm and each county, with a record of changes."""
    data = regions()
    areas = data["areas"]
    last = rd()[-1] if rd() else None
    now = []
    for a in areas:
        level, basis = a["level"], "weather data"
        if a["name"] == "Our farm" and last and last["risk_score"] is not None and time.time() - last["epoch"] < 6 * 3600:
            level, basis = level_of(last["risk_score"]), "farm sensor"
        ahead = level_of(index_of(a["f_soil"][min(7, len(a["f_soil"]) - 1)], num(a["temp"], 25), num(a["hum"], 55)))
        now.append({"name": a["name"], "lat": a["lat"], "lon": a["lon"], "level": level, "in7": ahead, "basis": basis})
        before = _warned.get((current_id(), a["name"]))
        if level != before and (before is not None or (a["name"] == "Our farm" and level >= 2)):
            warnings_log.append({"time": stamp(), "name": a["name"], "from": before, "to": level, "basis": basis})
        _warned[(current_id(), a["name"])] = level
    del warnings_log[:-200]
    return {"now": now, "history": warnings_log[::-1], "updated": data["updated"], "levels": LEVELS}
