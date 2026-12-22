from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from datetime import datetime, timezone, timedelta
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# Security Keys (Keep these matching your ESP32 code)
API_SECRET  = "ADANO-ESP32-KEY-2026"
CONTROL_PIN = "1234"

# Kenya Timezone (EAT = UTC+3)
EAT = timezone(timedelta(hours=3))

# AI Drought Prediction Model (Random Forest)
# Features: [soil_moisture_%, soil_temp_C, air_temp_C, humidity_%, pressure_hPa, light_lux]
# Classes:  0 = Normal, 1 = Moderate Drought Risk, 2 = Severe Drought Alert
X_train = np.array([
    [68, 20.5, 22.0, 74, 1016, 18000],
    [60, 21.5, 24.0, 68, 1015, 24000],
    [54, 22.5, 25.5, 62, 1014, 30000],  # 0: Normal
    [40, 26.0, 28.5, 48, 1011, 45000],
    [34, 28.0, 30.0, 42, 1010, 52000],
    [29, 29.5, 31.5, 38, 1009, 58000],  # 1: Moderate Risk
    [18, 33.0, 34.5, 26, 1006, 72000],
    [13, 35.0, 36.5, 21, 1004, 80000],
    [9,  37.5, 38.5, 18, 1002, 88000],  # 2: Severe Drought
])
y_train = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

model = RandomForestClassifier(n_estimators=60, random_state=42)
model.fit(X_train, y_train)

readings_db = []
control_state = {"pump_on": False, "auto_mode": True, "sms_alerts": 0}

class SensorPacket(BaseModel):
    device_id: str
    soil_moisture: float
    soil_temp: float
    air_temp: float
    humidity: float
    pressure: float
    light_lux: float
    lat: float
    lon: float
    sms_sent: bool = False

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/api/telemetry")
def receive_telemetry(pkt: SensorPacket, x_api_key: str = Header(None)):
    if x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Invalid ESP32 API Key")

    features = np.array([[
        pkt.soil_moisture, pkt.soil_temp, pkt.air_temp,
        pkt.humidity, pkt.pressure, pkt.light_lux
    ]])
    code = int(model.predict(features)[0])
    conf = round(float(np.max(model.predict_proba(features)[0])) * 100, 1)

    et_index = min(100, max(0, round(
        (pkt.air_temp * 1.4) + (pkt.soil_temp * 0.8) + (pkt.light_lux / 2500.0) - (pkt.humidity * 0.5)
    )))

    labels = {
        0: ("NORMAL CONDITIONS", "Soil moisture and evaporation rate are balanced."),
        1: ("MODERATE DROUGHT RISK", "Rising heat/light is accelerating soil moisture loss. Plan irrigation."),
        2: ("SEVERE DROUGHT ALERT", "Critical moisture deficit and high evaporation! Immediate irrigation required.")
    }
    status_text, advice = labels[code]

    if control_state["auto_mode"]:
        control_state["pump_on"] = (code == 2)
    if pkt.sms_sent:
        control_state["sms_alerts"] += 1

    now_eat = datetime.now(EAT)
    record = {
        "time_eat": now_eat.strftime("%Y-%m-%d %H:%M:%S EAT"),
        "epoch": now_eat.timestamp(),
        "device_id": pkt.device_id,
        "soil_moisture": round(pkt.soil_moisture, 1),
        "soil_temp": round(pkt.soil_temp, 1),
        "air_temp": round(pkt.air_temp, 1),
        "humidity": round(pkt.humidity, 1),
        "pressure": round(pkt.pressure, 1),
        "light_lux": round(pkt.light_lux, 0),
        "lat": round(pkt.lat, 6),
        "lon": round(pkt.lon, 6),
        "et_index": et_index,
        "code": code,
        "status": status_text,
        "confidence": conf,
        "advice": advice
    }
    readings_db.append(record)
    if len(readings_db) > 100:
        readings_db.pop(0)

    return {
        "drought_code": code,
        "status": status_text,
        "pump_on": control_state["pump_on"]
    }

@app.post("/api/control")
def update_control(pin: str, pump_on: bool = None, auto_mode: bool = None):
    if pin != CONTROL_PIN:
        raise HTTPException(status_code=403, detail="Wrong Control PIN")
    if pump_on is not None:
        control_state["pump_on"] = pump_on
        control_state["auto_mode"] = False
    if auto_mode is not None:
        control_state["auto_mode"] = auto_mode
    return control_state

@app.get("/api/dashboard")
def dashboard_data():
    return {"readings": readings_db, "control": control_state}
