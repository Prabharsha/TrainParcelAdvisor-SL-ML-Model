"""
api.py  —  TrainParcelAdvisor SL  (v3)
FastAPI prediction service.

Start server:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

API docs (Swagger UI):
    http://localhost:8000/docs
"""

import csv
from collections import deque
from datetime    import datetime, timedelta
from pathlib     import Path
from typing      import Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─────────────────────────────── paths ───────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

RF_PATH = MODELS_DIR / "rf_route_duration_model.pkl"
GB_PATH = MODELS_DIR / "gb_weather_adjusted_duration_model.pkl"

# ─────────────────────────────── app ─────────────────────────────────────────
app = FastAPI(
    title       = "TrainParcelAdvisor SL",
    description = "Parcel delivery duration & weather-risk prediction for Sri Lanka railways.",
    version     = "3.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ─────────────────────────────── train definitions ───────────────────────────
NAMED_TRAINS = {
    1001: {"name": "Ruhunu Kumari",   "type": "Express",    "departs": "06:30",
           "stops": ["FOT","MDA","RGM","GPH","PLG","KMA","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","HPT","BDA","ELL","BAD"]},
    1002: {"name": "Podi Menike",     "type": "Express",    "departs": "09:45",
           "stops": ["FOT","MDA","RGM","GPH","PLG","PDA","GEY","GPL","NWP","WLA","HTN","NOA","HPT","BDA","ELL","BAD"]},
    1003: {"name": "Udarata Menike",  "type": "Intercity",  "departs": "08:15",
           "stops": ["FOT","MDA","RGM","GPH","VGD","PLG","KMA","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","BDA","ELL","BAD"]},
    1004: {"name": "Intercity",       "type": "Intercity",  "departs": "07:00",
           "stops": ["FOT","MDA","KLA","RGM","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA","IKT","BNA","KGW","PLT","PDA"]},
    1005: {"name": "Night Mail",      "type": "Night Mail", "departs": "22:00",
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA",
                     "IKT","BNA","KGW","PLT","PDA","GEY","GPL","ULP","NWP","INO","GBD","WLA","IWL","RZL","HTN","KGA","TKL",
                     "WTG","GWN","RDL","NOA","PKP","ABL","PPL","OHA","IGH","HPT","DLA","BDA","KNM","HLO","KEL","ELL","DDR","UDW","HEA","BAD"]},
    1006: {"name": "Local",           "type": "Local",      "departs": "05:40",
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG"]},
    1007: {"name": "Local",           "type": "Local",      "departs": "10:20",
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA",
                     "IKT","BNA","KGW","PLT","PDA","GEY","GPL","ULP","NWP","INO","GBD","WLA"]},
    1008: {"name": "Local",           "type": "Local",      "departs": "14:35",
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM"]},
    1009: {"name": "Expo Rail",       "type": "Special",    "departs": "07:30",
           "stops": ["FOT","MDA","RGM","GPH","VGD","PLG","PDA","BAD"]},
    1010: {"name": "Denuwara Menike", "type": "Express",    "departs": "15:35",
           "stops": ["FOT","MDA","RGM","GPH","PLG","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","HPT","BDA","ELL","BAD"]},
}

TYPE_PRIORITY  = {"Express": 1, "Special": 2, "Intercity": 3, "Local": 4, "Night Mail": 5}
TYPE_SPEED_KMH = {"Express": 70, "Intercity": 65, "Night Mail": 45, "Local": 40, "Special": 75}

WEATHER_SEVERITY = {
    "clear": 0, "sunny": 0,
    "partly cloudy": 1, "partly_cloudy": 1,
    "cloudy": 2, "overcast": 2,
    "light rain": 3, "light_rain": 3, "drizzle": 3,
    "moderate rain": 4, "moderate_rain": 4,
    "heavy rain": 5, "heavy_rain": 5,
    "thunderstorm": 6, "storm": 6,
    "fog": 4, "mist": 2,
}
WEATHER_FLOOR_MULTIPLIER = {
    0: 1.00, 1: 1.02, 2: 1.05, 3: 1.10, 4: 1.18, 5: 1.30, 6: 1.50,
}
SEASON_ENC    = {"inter": 0, "maha": 1, "yala": 2, "dry": 3, "wet": 2}
TRAINTYPE_ENC = {"Express": 0, "Intercity": 1, "Special": 2, "Local": 3, "Night Mail": 4}

# ─────────────────────────────── startup state ───────────────────────────────
stations       = {}
station_graph  = {}
dist_from_fort = {}
rf_bundle      = {}
gb_bundle      = {}


@app.on_event("startup")
def load_resources():
    global stations, station_graph, dist_from_fort, rf_bundle, gb_bundle

    # Stations
    with open(DATA_DIR / "stations.csv", "r") as f:
        for row in csv.DictReader(f):
            sid  = row["station_id"].strip()
            conn = [c.strip() for c in row["connections"].split(",") if c.strip()]
            stations[sid]       = {"name": row["station_name"].strip(),
                                    "lat":  float(row["latitude"]),
                                    "lon":  float(row["longitude"]),
                                    "connections": conn}
            station_graph[sid]  = conn
            dist_from_fort[sid] = float(row["distance"])

    # Models
    if not RF_PATH.exists() or not GB_PATH.exists():
        raise RuntimeError(
            "Trained models not found. Run  python train.py  first."
        )
    rf_bundle.update(joblib.load(RF_PATH))
    gb_bundle.update(joblib.load(GB_PATH))
    print(f"[startup] Loaded {len(stations)} stations.")
    print(f"[startup] RF  model trained on {rf_bundle.get('trained_on', 'unknown')}")
    print(f"[startup] GB  model trained on {gb_bundle.get('trained_on', 'unknown')}")


# ─────────────────────────────── helpers ─────────────────────────────────────
def bfs_path(start, end):
    if start == end: return [start]
    q, visited = deque([[start]]), {start}
    while q:
        path = q.popleft()
        for nb in station_graph.get(path[-1], []):
            if nb not in visited:
                if nb == end: return path + [nb]
                visited.add(nb); q.append(path + [nb])
    return None

def seg_km(a, b):
    return abs(dist_from_fort[b] - dist_from_fort[a])

def enc_weather(s):
    if not s: return 1
    k = str(s).strip().lower()
    if k in WEATHER_SEVERITY: return WEATHER_SEVERITY[k]
    for key, val in WEATHER_SEVERITY.items():
        if key in k or k in key: return val
    return 1

def enc_traintype(t):
    return TRAINTYPE_ENC.get(str(t).strip(), 3)

def climate_for_station(sid):
    d = dist_from_fort.get(sid, 0)
    if d > 160: return 2
    if d > 80:  return 1
    return 0

def season_for_month(month):
    if   month in [12, 1, 2]:  return 1
    elif month in [4,  5, 6]:  return 2
    elif month in [7,  8, 9]:  return 3
    else:                      return 0

def find_best_train(from_s, to_s):
    eligible = []
    for tid, t in NAMED_TRAINS.items():
        stops = t["stops"]
        if from_s in stops and to_s in stops:
            fi, ti = stops.index(from_s), stops.index(to_s)
            if fi < ti:
                eligible.append((TYPE_PRIORITY[t["type"]], tid, t))
    if not eligible: return None, None
    eligible.sort(); return eligible[0][1], eligible[0][2]

def get_train_stop_path(from_s, to_s, train):
    stops = train["stops"]; fi = stops.index(from_s); ti = stops.index(to_s)
    return stops[fi: ti + 1]

def fmt_h(h):
    return f"{int(h)}h {int((h % 1) * 60):02d}m"


# ─────────────────────────────── Pydantic schemas ────────────────────────────
class WeatherInput(BaseModel):
    temperature:       float = Field(28.0,  description="°C")
    humidity:          float = Field(70.0,  description="% relative humidity")
    wind_speed:        float = Field(8.0,   description="m/s")
    precipitation:     float = Field(0.0,   description="mm")
    visibility:        float = Field(10.0,  description="km")
    pressure:          float = Field(1013.0,description="hPa")
    weather_condition: str   = Field("Partly Cloudy", description="e.g. Clear, Heavy Rain, Thunderstorm")
    chance_of_rain:    float = Field(20.0,  description="%")


class PredictRequest(BaseModel):
    from_station: str              = Field(..., example="FOT")
    to_station:   str              = Field(..., example="BAD")
    weather:      WeatherInput
    booking_date: Optional[str]    = Field(None, example="2025-06-15", description="YYYY-MM-DD")
    booking_time: Optional[str]    = Field(None, example="06:30",      description="HH:MM")


class PredictResponse(BaseModel):
    from_station:              str
    from_station_name:         str
    to_station:                str
    to_station_name:           str
    inference_path:            str
    total_distance_km:         float
    num_hops:                  int
    recommended_train:         str
    train_type:                str
    scheduled_departure:       str
    base_duration:             str
    base_duration_hours:       float
    weather_adjusted_duration: str
    weather_adjusted_hours:    float
    weather_floor_applied:     float
    estimated_base_arrival:    str
    estimated_weather_arrival: str
    weather_condition:         str
    weather_risk_level:        str
    weather_advisory:          str
    model_versions:            dict


# ─────────────────────────────── core predictor ──────────────────────────────
def run_prediction(req: PredictRequest) -> dict:
    rf = rf_bundle["model"]
    gb = gb_bundle["model"]

    from_s = req.from_station.upper().strip()
    to_s   = req.to_station.upper().strip()

    if from_s not in stations: raise HTTPException(400, f"Unknown station: {from_s}")
    if to_s   not in stations: raise HTTPException(400, f"Unknown station: {to_s}")
    if from_s == to_s:         raise HTTPException(400, "from_station and to_station must differ")

    train_id, best_train = find_best_train(from_s, to_s)
    if best_train:
        train_type, train_name, departs_str = (
            best_train["type"], best_train["name"], best_train["departs"]
        )
    else:
        train_type, train_name, departs_str = "Express", "No direct service (Express estimate)", "08:00"

    train_enc = enc_traintype(train_type)
    avg_speed = TYPE_SPEED_KMH.get(train_type, 50)

    path = (get_train_stop_path(from_s, to_s, best_train)
            if best_train else bfs_path(from_s, to_s))
    if not path:
        raise HTTPException(400, f"No path found between {from_s} and {to_s}")

    booking_date = req.booking_date or datetime.now().strftime("%Y-%m-%d")
    booking_time = req.booking_time or datetime.now().strftime("%H:%M")
    j_season     = season_for_month(datetime.strptime(booking_date, "%Y-%m-%d").month)

    wd            = req.weather
    temperature   = wd.temperature
    humidity      = wd.humidity
    wind_speed    = wd.wind_speed
    precipitation = wd.precipitation
    w_cond_enc    = enc_weather(wd.weather_condition)

    base_total_h = weather_total_h = total_dist_km = 0.0

    for i in range(1, len(path)):
        prev_sid = path[i - 1]; curr_sid = path[i]
        s_dist   = seg_km(prev_sid, curr_sid)
        cum_d    = dist_from_fort.get(curr_sid, 0) - dist_from_fort.get(from_s, 0)
        s_lat    = stations[curr_sid]["lat"]
        s_lon    = stations[curr_sid]["lon"]
        climate  = climate_for_station(curr_sid)
        sched_h  = s_dist / avg_speed if avg_speed > 0 else 0.0
        total_dist_km += s_dist

        x1 = np.array([[s_dist, cum_d, s_lat, s_lon,
                         train_enc, j_season, climate, sched_h]])
        seg_base = max(1 / 60, float(rf.predict(x1)[0]))

        x2 = np.array([[s_dist, cum_d, s_lat, s_lon,
                         train_enc, j_season, climate, sched_h,
                         w_cond_enc, temperature, humidity,
                         wind_speed, precipitation]])
        seg_weather = max(1 / 60, float(gb.predict(x2)[0]))

        base_total_h    += seg_base
        weather_total_h += seg_weather

    floor_multiplier = WEATHER_FLOOR_MULTIPLIER.get(w_cond_enc, 1.0)
    weather_floor_h  = base_total_h * floor_multiplier
    weather_total_h  = max(base_total_h, weather_total_h, weather_floor_h)

    depart_dt  = datetime.strptime(f"{booking_date} {departs_str}", "%Y-%m-%d %H:%M")
    booking_dt = datetime.strptime(f"{booking_date} {booking_time}", "%Y-%m-%d %H:%M")
    if depart_dt < booking_dt:
        depart_dt += timedelta(days=1)

    base_arrival    = depart_dt + timedelta(hours=base_total_h)
    weather_arrival = depart_dt + timedelta(hours=weather_total_h)

    delay_ratio = weather_total_h / base_total_h if base_total_h > 0 else 1.0
    if   delay_ratio >= 1.35 or w_cond_enc >= 6:
        risk, adv = "CRITICAL", "Severe weather. Major delays expected. Consider postponing."
    elif delay_ratio >= 1.15 or w_cond_enc >= 4:
        risk, adv = "HIGH",     "Adverse weather. Significant delays likely."
    elif delay_ratio >= 1.05 or w_cond_enc >= 2:
        risk, adv = "MEDIUM",   "Moderate weather impact. Minor delays possible."
    else:
        risk, adv = "LOW",      "Good conditions. Journey should be on schedule."

    return {
        "from_station":              from_s,
        "from_station_name":         stations[from_s]["name"],
        "to_station":                to_s,
        "to_station_name":           stations[to_s]["name"],
        "inference_path":            " -> ".join(path),
        "total_distance_km":         round(total_dist_km, 2),
        "num_hops":                  len(path) - 1,
        "recommended_train":         train_name,
        "train_type":                train_type,
        "scheduled_departure":       depart_dt.strftime("%Y-%m-%d %H:%M"),
        "base_duration":             fmt_h(base_total_h),
        "base_duration_hours":       round(base_total_h, 3),
        "weather_adjusted_duration": fmt_h(weather_total_h),
        "weather_adjusted_hours":    round(weather_total_h, 3),
        "weather_floor_applied":     round(floor_multiplier, 2),
        "estimated_base_arrival":    base_arrival.strftime("%Y-%m-%d %H:%M"),
        "estimated_weather_arrival": weather_arrival.strftime("%Y-%m-%d %H:%M"),
        "weather_condition":         wd.weather_condition,
        "weather_risk_level":        risk,
        "weather_advisory":          adv,
        "model_versions": {
            "rf": rf_bundle.get("version", "unknown"),
            "gb": gb_bundle.get("version", "unknown"),
        },
    }


# ─────────────────────────────── endpoints ───────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """Service health & model status."""
    rf_ok = bool(rf_bundle)
    gb_ok = bool(gb_bundle)
    return {
        "status":         "ok" if (rf_ok and gb_ok) else "degraded",
        "stations_loaded": len(stations),
        "models": {
            "rf": {"loaded": rf_ok, "trained_on": rf_bundle.get("trained_on"),
                   "r2": round(rf_bundle.get("metrics", {}).get("r2", 0), 4)},
            "gb": {"loaded": gb_ok, "trained_on": gb_bundle.get("trained_on"),
                   "r2": round(gb_bundle.get("metrics", {}).get("r2", 0), 4)},
        },
    }


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    """
    Predict parcel delivery duration and estimated arrival time.

    - **from_station** / **to_station**: 3-letter station codes (e.g. `FOT`, `BAD`, `PDA`)
    - **weather**: current or forecast weather at origin
    - **booking_date** / **booking_time**: when the parcel is dispatched (defaults to now)
    """
    return run_prediction(req)


@app.get("/api/v1/stations", tags=["Reference"])
def list_stations():
    """List all stations with name, coordinates, and distance from Colombo Fort."""
    return [
        {"station_id": sid,
         "name":       info["name"],
         "lat":        info["lat"],
         "lon":        info["lon"],
         "distance_km": dist_from_fort[sid]}
        for sid, info in sorted(stations.items(), key=lambda x: dist_from_fort[x[0]])
    ]


@app.get("/api/v1/stations/{station_id}", tags=["Reference"])
def get_station(station_id: str):
    """Get details for a single station."""
    sid = station_id.upper().strip()
    if sid not in stations:
        raise HTTPException(404, f"Station '{sid}' not found")
    return {"station_id": sid, **stations[sid], "distance_km": dist_from_fort[sid]}


@app.get("/api/v1/trains", tags=["Reference"])
def list_trains():
    """List all named trains with their stop sequences."""
    return [
        {"train_id": tid,
         "name":     t["name"],
         "type":     t["type"],
         "departs":  t["departs"],
         "num_stops": len(t["stops"]),
         "stops":    t["stops"]}
        for tid, t in NAMED_TRAINS.items()
    ]


@app.get("/api/v1/trains/{train_id}/path", tags=["Reference"])
def train_path(train_id: int, from_station: str, to_station: str):
    """Return the stop sequence for a given train between two stations."""
    if train_id not in NAMED_TRAINS:
        raise HTTPException(404, f"Train {train_id} not found")
    train = NAMED_TRAINS[train_id]
    from_s, to_s = from_station.upper(), to_station.upper()
    if from_s not in train["stops"] or to_s not in train["stops"]:
        raise HTTPException(400, "One or both stations not served by this train")
    fi, ti = train["stops"].index(from_s), train["stops"].index(to_s)
    if fi >= ti:
        raise HTTPException(400, "from_station must appear before to_station on this train")
    return {"train_id": train_id, "path": train["stops"][fi: ti + 1]}
