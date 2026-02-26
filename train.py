"""
train.py  —  TrainParcelAdvisor SL  (v3)
ML Training Pipeline: trains and saves both Random Forest and Gradient Boosting models.

Usage:
    python generate_data.py   # only needed once (creates synthetic training data)
    python train.py
"""

import json, csv, warnings
from pathlib import Path

import numpy  as np
import pandas as pd
import joblib
from collections import deque
from datetime    import datetime

from sklearn.ensemble      import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics       import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("  TrainParcelAdvisor SL — ML Training Pipeline  (v3)")
print("=" * 70)

# ── Train definitions ─────────────────────────────────────────────────────────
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

# ── Load stations ─────────────────────────────────────────────────────────────
print("\n[1/6] Loading stations data...")
stations       = {}
station_graph  = {}
dist_from_fort = {}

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

print(f"    Loaded {len(stations)} stations.")
print(f"    Network spans {dist_from_fort['BAD']:.1f} km (FOT → BAD)")

# ── Utilities ─────────────────────────────────────────────────────────────────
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

def enc_season(s):
    return SEASON_ENC.get(str(s).strip().lower(), 0) if s else 0

def enc_traintype(t):
    return TRAINTYPE_ENC.get(str(t).strip(), 3)

def climate_for_station(sid):
    d = dist_from_fort.get(sid, 0)
    if d > 160: return 2
    if d > 80:  return 1
    return 0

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
    stops = train["stops"]
    fi    = stops.index(from_s); ti = stops.index(to_s)
    return stops[fi: ti + 1]

# ── Load historical data ──────────────────────────────────────────────────────
print("\n[2/6] Loading and parsing historical delivery data...")

def load_json_robust(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        data = json.loads(raw)
        if isinstance(data, list): return data
        if isinstance(data, dict):
            for k in ["journeys", "data", "records", "deliveries"]:
                if k in data and isinstance(data[k], list): return data[k]
            return [data]
    except json.JSONDecodeError:
        pass
    records, decoder, pos, errors = [], json.JSONDecoder(), 0, 0
    while pos < len(raw):
        while pos < len(raw) and raw[pos] in " \t\n\r,[]": pos += 1
        if pos >= len(raw): break
        try:
            obj, pos = decoder.raw_decode(raw, pos)
            if isinstance(obj, dict):   records.append(obj)
            elif isinstance(obj, list): records.extend(o for o in obj if isinstance(o, dict))
        except json.JSONDecodeError:
            pos += 1; errors += 1
            if errors > 5000: break
    if records: return records
    raise ValueError("Cannot parse historical_deliveries.json — run generate_data.py first.")

journeys = load_json_robust(DATA_DIR / "historical_deliveries.json")
print(f"    Found {len(journeys)} journeys.")

# ── Build segment-level training data ────────────────────────────────────────
print("\n[3/6] Building segment-level training dataset...")
seg_rows_m1, seg_rows_m2, skipped = [], [], 0

for j in journeys:
    try:
        start_sid = j.get("start_station", "")
        end_sid   = j.get("end_station",   "")
        if start_sid not in stations or end_sid not in stations:
            skipped += 1; continue

        wb       = j.get("weather", {})
        j_temp   = float(wb.get("temperature",   28.0))
        j_humid  = float(wb.get("humidity",      70.0))
        j_wind   = float(wb.get("wind_speed",     8.0))
        j_precip = float(wb.get("precipitation",  0.0))
        j_season = enc_season(wb.get("season", "inter"))

        _, best_train = find_best_train(start_sid, end_sid)
        train_enc = enc_traintype(best_train["type"]) if best_train else 3

        seg_list  = j.get("stations", j.get("route", {}).get("stations", []))
        if not seg_list: continue

        prev_sid = start_sid
        for seg in seg_list:
            seg_sid   = seg.get("station_id", "")
            seg_sched = float(seg.get("scheduled_duration", 0.0))
            seg_act   = float(seg.get("actual_duration",    0.0))
            if seg_sid not in stations or seg_act <= 0 or seg_sched <= 0:
                prev_sid = seg_sid if seg_sid in stations else prev_sid
                continue

            s_dist  = seg_km(prev_sid, seg_sid)
            cum_d   = dist_from_fort.get(seg_sid, 0) - dist_from_fort.get(start_sid, 0)
            s_lat   = stations[seg_sid]["lat"]
            s_lon   = stations[seg_sid]["lon"]
            climate = climate_for_station(seg_sid)
            s_wenc  = enc_weather(seg.get("weather", "Partly Cloudy"))

            seg_rows_m1.append({
                "segment_distance_km": s_dist,        "cumulative_dist_km":  cum_d,
                "station_lat":         s_lat,          "station_lon":         s_lon,
                "train_type_enc":      train_enc,      "season_enc":          j_season,
                "climate_enc":         climate,        "scheduled_duration":  seg_sched,
                "actual_duration":     seg_act,
            })
            seg_rows_m2.append({
                "segment_distance_km": s_dist,        "cumulative_dist_km":  cum_d,
                "station_lat":         s_lat,          "station_lon":         s_lon,
                "train_type_enc":      train_enc,      "season_enc":          j_season,
                "climate_enc":         climate,        "scheduled_duration":  seg_sched,
                "seg_weather_enc":     s_wenc,         "journey_temp":        j_temp,
                "journey_humidity":    j_humid,        "journey_wind":        j_wind,
                "journey_precip":      j_precip,       "actual_duration":     seg_act,
            })
            prev_sid = seg_sid
    except Exception:
        skipped += 1

df_m1 = pd.DataFrame(seg_rows_m1).dropna()
df_m2 = pd.DataFrame(seg_rows_m2).dropna()
print(f"    Segment rows for Model 1 : {len(df_m1):,}")
print(f"    Segment rows for Model 2 : {len(df_m2):,}")
if skipped: print(f"    Journeys skipped         : {skipped}")

# ── Feature arrays ────────────────────────────────────────────────────────────
print("\n[4/6] Preparing feature arrays...")

MODEL1_FEATURES = [
    "segment_distance_km", "cumulative_dist_km",
    "station_lat", "station_lon",
    "train_type_enc", "season_enc", "climate_enc", "scheduled_duration",
]
MODEL2_FEATURES = MODEL1_FEATURES + [
    "seg_weather_enc", "journey_temp", "journey_humidity",
    "journey_wind", "journey_precip",
]
TARGET = "actual_duration"

X1 = df_m1[MODEL1_FEATURES].values; y1 = df_m1[TARGET].values
X2 = df_m2[MODEL2_FEATURES].values; y2 = df_m2[TARGET].values

print(f"    Model 1: {X1.shape[0]:,} samples × {X1.shape[1]} features")
print(f"    Model 2: {X2.shape[0]:,} samples × {X2.shape[1]} features")

X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y1, test_size=0.2, random_state=42)
X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.2, random_state=42)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[5/6] Training models...")

print("\n  Model 1: Random Forest (Base Segment Duration)")
rf = RandomForestRegressor(
    n_estimators=200, max_depth=12, min_samples_split=4,
    min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1
)
rf.fit(X1_tr, y1_tr)
y1_pr = rf.predict(X1_te)
mae1, rmse1, r2_1 = (mean_absolute_error(y1_te, y1_pr),
                     np.sqrt(mean_squared_error(y1_te, y1_pr)),
                     r2_score(y1_te, y1_pr))
print(f"    MAE : {mae1*60:.1f} min  |  RMSE : {rmse1*60:.1f} min  |  R² : {r2_1:.4f}")
fi1 = pd.Series(rf.feature_importances_, index=MODEL1_FEATURES).sort_values(ascending=False)
print("    Top 5 features:")
for feat, imp in fi1.head(5).items():
    print(f"      {feat:<25} {imp:.4f}")

print("\n  Model 2: Gradient Boosting (Weather-Adjusted Segment Duration)")
gb = GradientBoostingRegressor(
    n_estimators=200, max_depth=5, learning_rate=0.08,
    subsample=0.85, min_samples_split=4, min_samples_leaf=2, random_state=42
)
gb.fit(X2_tr, y2_tr)
y2_pr = gb.predict(X2_te)
mae2, rmse2, r2_2 = (mean_absolute_error(y2_te, y2_pr),
                     np.sqrt(mean_squared_error(y2_te, y2_pr)),
                     r2_score(y2_te, y2_pr))
print(f"    MAE : {mae2*60:.1f} min  |  RMSE : {rmse2*60:.1f} min  |  R² : {r2_2:.4f}")
fi2 = pd.Series(gb.feature_importances_, index=MODEL2_FEATURES).sort_values(ascending=False)
print("    Top 5 features:")
for feat, imp in fi2.head(5).items():
    print(f"      {feat:<25} {imp:.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
print("\n[6/6] Saving models...")

joblib.dump(
    {"model": rf, "features": MODEL1_FEATURES,
     "metrics": {"mae_h": mae1, "rmse_h": rmse1, "r2": r2_1},
     "version": "v3", "trained_on": datetime.now().isoformat()},
    MODELS_DIR / "rf_route_duration_model.pkl", compress=3
)
joblib.dump(
    {"model": gb, "features": MODEL2_FEATURES,
     "metrics": {"mae_h": mae2, "rmse_h": rmse2, "r2": r2_2},
     "weather_floor": WEATHER_FLOOR_MULTIPLIER,
     "version": "v3", "trained_on": datetime.now().isoformat()},
    MODELS_DIR / "gb_weather_adjusted_duration_model.pkl", compress=3
)

print("    models/rf_route_duration_model.pkl            saved")
print("    models/gb_weather_adjusted_duration_model.pkl saved")

print(f"""
{"=" * 70}
  TRAINING SUMMARY
{"=" * 70}
  Model 1  —  Random Forest  (Base Segment Duration)
    Samples  : {X1.shape[0]:,}  segments   |  Features : {X1.shape[1]}
    MAE : {mae1*60:.1f} min  |  RMSE : {rmse1*60:.1f} min  |  R² : {r2_1:.4f}

  Model 2  —  Gradient Boosting  (Weather-Adjusted)
    Samples  : {X2.shape[0]:,}  segments   |  Features : {X2.shape[1]}
    MAE : {mae2*60:.1f} min  |  RMSE : {rmse2*60:.1f} min  |  R² : {r2_2:.4f}
{"=" * 70}
""")
