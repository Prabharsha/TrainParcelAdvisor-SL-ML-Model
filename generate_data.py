"""
generate_data.py  —  TrainParcelAdvisor SL
Generates synthetic historical_deliveries.json for model training.
Run once before train.py.
"""

import json, csv, random, os
from pathlib import Path

random.seed(42)

# ── Station sequence (linear main line) ─────────────────────────────────────
STATION_ORDER = [
    "FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH",
    "VGD","MIG","APS","ALW","PLG","RBK","KMA","IKT","BNA","KGW",
    "PLT","PDA","GEY","GPL","ULP","NWP","INO","GBD","WLA","IWL",
    "RZL","HTN","KGA","TKL","WTG","GWN","RDL","NOA","PKP","ABL",
    "PPL","OHA","IGH","HPT","DLA","BDA","KNM","HLO","KEL","ELL",
    "DDR","UDW","HEA","BAD",
]

# Load station distances from CSV
BASE_DIR  = Path(__file__).parent
dist_map  = {}
with open(BASE_DIR / "data" / "stations.csv", newline="") as f:
    for row in csv.DictReader(f):
        dist_map[row["station_id"].strip()] = float(row["distance"])

# ── Named trains with their stop sequences ──────────────────────────────────
NAMED_TRAINS = {
    1001: {"name": "Ruhunu Kumari",   "type": "Express",    "departs": "06:30",
           "speed": 70,
           "stops": ["FOT","MDA","RGM","GPH","PLG","KMA","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","HPT","BDA","ELL","BAD"]},
    1002: {"name": "Podi Menike",     "type": "Express",    "departs": "09:45",
           "speed": 70,
           "stops": ["FOT","MDA","RGM","GPH","PLG","PDA","GEY","GPL","NWP","WLA","HTN","NOA","HPT","BDA","ELL","BAD"]},
    1003: {"name": "Udarata Menike",  "type": "Intercity",  "departs": "08:15",
           "speed": 65,
           "stops": ["FOT","MDA","RGM","GPH","VGD","PLG","KMA","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","BDA","ELL","BAD"]},
    1004: {"name": "Intercity",       "type": "Intercity",  "departs": "07:00",
           "speed": 65,
           "stops": ["FOT","MDA","KLA","RGM","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA","IKT","BNA","KGW","PLT","PDA"]},
    1005: {"name": "Night Mail",      "type": "Night Mail", "departs": "22:00",
           "speed": 45,
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA",
                     "IKT","BNA","KGW","PLT","PDA","GEY","GPL","ULP","NWP","INO","GBD","WLA","IWL","RZL","HTN","KGA","TKL",
                     "WTG","GWN","RDL","NOA","PKP","ABL","PPL","OHA","IGH","HPT","DLA","BDA","KNM","HLO","KEL","ELL","DDR","UDW","HEA","BAD"]},
    1006: {"name": "Local",           "type": "Local",      "departs": "05:40",
           "speed": 40,
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG"]},
    1007: {"name": "Local",           "type": "Local",      "departs": "10:20",
           "speed": 40,
           "stops": ["FOT","MDA","DAG","KLA","WSL","HUN","EDM","RGM","GAN","GPH","VGD","MIG","APS","ALW","PLG","RBK","KMA",
                     "IKT","BNA","KGW","PLT","PDA","GEY","GPL","ULP","NWP","INO","GBD","WLA"]},
    1009: {"name": "Expo Rail",       "type": "Special",    "departs": "07:30",
           "speed": 75,
           "stops": ["FOT","MDA","RGM","GPH","VGD","PLG","PDA","BAD"]},
    1010: {"name": "Denuwara Menike", "type": "Express",    "departs": "15:35",
           "speed": 70,
           "stops": ["FOT","MDA","RGM","GPH","PLG","PDA","GEY","GPL","NWP","WLA","HTN","TKL","NOA","HPT","BDA","ELL","BAD"]},
}

WEATHER_CONDITIONS = [
    ("Clear",         0, 1.00),
    ("Sunny",         0, 1.00),
    ("Partly Cloudy", 1, 1.02),
    ("Cloudy",        2, 1.05),
    ("Overcast",      2, 1.05),
    ("Drizzle",       3, 1.10),
    ("Light Rain",    3, 1.10),
    ("Moderate Rain", 4, 1.18),
    ("Heavy Rain",    5, 1.30),
    ("Thunderstorm",  6, 1.50),
    ("Fog",           4, 1.18),
    ("Mist",          2, 1.05),
]

SEASONS = ["inter", "maha", "yala", "dry"]

WEATHER_TEMP = {
    "Clear": (28, 35), "Sunny": (30, 36), "Partly Cloudy": (25, 32),
    "Cloudy": (22, 29), "Overcast": (20, 27), "Drizzle": (18, 24),
    "Light Rain": (17, 23), "Moderate Rain": (16, 22), "Heavy Rain": (14, 20),
    "Thunderstorm": (13, 20), "Fog": (12, 18), "Mist": (15, 22),
}


def rand_weather():
    """Pick a random weather condition, weighted towards common ones."""
    weights = [20, 10, 20, 10, 8, 8, 10, 6, 4, 2, 1, 1]
    cond, _, multiplier = random.choices(WEATHER_CONDITIONS, weights=weights, k=1)[0]
    t_range = WEATHER_TEMP.get(cond, (22, 30))
    temp     = round(random.uniform(*t_range), 1)
    humidity = round(random.uniform(55, 98) if multiplier > 1.05 else random.uniform(45, 75), 1)
    wind     = round(random.uniform(0, 15) if multiplier <= 1.05 else random.uniform(10, 40), 1)
    precip   = round(0 if multiplier <= 1.02 else (multiplier - 1) * random.uniform(5, 60), 2)
    return cond, temp, humidity, wind, precip, multiplier


def make_journey(train_id, train, start_idx, end_idx):
    stops      = train["stops"]
    speed      = train["speed"]
    sub_stops  = stops[start_idx: end_idx + 1]
    start_sid  = sub_stops[0]
    end_sid    = sub_stops[-1]
    season     = random.choice(SEASONS)

    j_cond, j_temp, j_humid, j_wind, j_precip, _ = rand_weather()

    station_segs = []
    for i in range(1, len(sub_stops)):
        prev = sub_stops[i - 1]
        curr = sub_stops[i]
        seg_dist     = abs(dist_map[curr] - dist_map[prev])
        sched_h      = seg_dist / speed

        seg_cond, _, _, _, _, seg_mult = rand_weather()
        # Actual = scheduled * weather_mult * gaussian noise
        noise       = random.gauss(1.0, 0.07)
        actual_h    = max(sched_h * 0.85, sched_h * seg_mult * noise)

        station_segs.append({
            "station_id":           curr,
            "scheduled_duration":   round(sched_h, 5),
            "actual_duration":      round(actual_h, 5),
            "weather":              seg_cond,
        })

    return {
        "journey_id":    f"J{train_id:04d}_{start_sid}_{end_sid}_{random.randint(1000,9999)}",
        "train_id":      train_id,
        "start_station": start_sid,
        "end_station":   end_sid,
        "weather": {
            "temperature":   j_temp,
            "humidity":      j_humid,
            "wind_speed":    j_wind,
            "precipitation": j_precip,
            "season":        season,
            "condition":     j_cond,
        },
        "stations": station_segs,
    }


def build_dataset(n_journeys: int = 800) -> list:
    journeys = []
    for _ in range(n_journeys):
        tid   = random.choice(list(NAMED_TRAINS.keys()))
        train = NAMED_TRAINS[tid]
        stops = train["stops"]
        if len(stops) < 2:
            continue
        si    = random.randint(0, len(stops) - 2)
        max_ei = min(si + random.randint(1, 12), len(stops) - 1)
        ei     = random.randint(si + 1, max_ei)
        try:
            j = make_journey(tid, train, si, ei)
            if j["stations"]:
                journeys.append(j)
        except Exception:
            pass
    return journeys


if __name__ == "__main__":
    print("Generating synthetic historical delivery data...")
    data = build_dataset(n_journeys=800)
    out  = BASE_DIR / "data" / "historical_deliveries.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(data)} journeys → {out}")
    total_segs = sum(len(j["stations"]) for j in data)
    print(f"  Total segment records : {total_segs:,}")
    print("Done.")
