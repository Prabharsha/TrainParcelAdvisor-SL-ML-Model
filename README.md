# TrainParcelAdvisor SL — ML Model & Prediction API (v3)

Parcel delivery duration prediction for Sri Lanka's main railway line (Colombo Fort → Badulla).  
Two ML models predict segment-level travel time with and without live weather adjustment, then expose a FastAPI service for real-time predictions.

---

## Project Structure

```
TrainParcelAdvisor-SL-modal/
├── data/
│   ├── stations.csv                   ← 54 stations with coordinates & distances
│   └── historical_deliveries.json     
├── models/
│   ├── rf_route_duration_model.pkl    
│   └── gb_weather_adjusted_duration_model.pkl
├── generate_data.py                   
├── train.py                           
├── api.py                             
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate training data
```bash
python generate_data.py
```
Creates `data/historical_deliveries.json` (~800 synthetic journeys, ~6 000 segment records).

### 3. Train the models
```bash
python train.py
```
Trains two models and saves them to `models/`:
- `rf_route_duration_model.pkl` — Random Forest (base segment duration, no weather)
- `gb_weather_adjusted_duration_model.pkl` — Gradient Boosting (weather-adjusted duration)

### 4. Start the API
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs:  `http://localhost:8000/docs`

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Service health & model metadata |
| `POST` | `/api/v1/predict` | Predict delivery duration |
| `GET`  | `/api/v1/stations` | List all 54 stations |
| `GET`  | `/api/v1/stations/{id}` | Single station details |
| `GET`  | `/api/v1/trains` | List all named trains |
| `GET`  | `/api/v1/trains/{id}/path` | Train stop path between two stations |

---

## Example Prediction Request

**POST** `/api/v1/predict`

```json
{
  "from_station": "FOT",
  "to_station": "BAD",
  "booking_date": "2025-06-15",
  "booking_time": "06:00",
  "weather": {
    "temperature": 28.0,
    "humidity": 65.0,
    "wind_speed": 5.0,
    "precipitation": 0.0,
    "visibility": 12.0,
    "pressure": 1015.0,
    "weather_condition": "Clear",
    "chance_of_rain": 5.0
  }
}
```

**Response (abbreviated)**

```json
{
  "from_station": "FOT",
  "from_station_name": "Colombo Fort",
  "to_station": "BAD",
  "to_station_name": "Badulla",
  "recommended_train": "Ruhunu Kumari",
  "train_type": "Express",
  "scheduled_departure": "2025-06-15 06:30",
  "base_duration": "9h 58m",
  "weather_adjusted_duration": "9h 58m",
  "estimated_base_arrival": "2025-06-15 16:28",
  "estimated_weather_arrival": "2025-06-15 16:28",
  "weather_risk_level": "LOW",
  "weather_advisory": "Good conditions. Journey should be on schedule."
}
```

---

## Station Codes (key stops)

| Code | Station | Distance from FOT |
|------|---------|-------------------|
| FOT  | Colombo Fort | 0 km |
| MDA  | Maradana | 2.5 km |
| RGM  | Ragama | 23 km |
| GPH  | Gampaha | 30 km |
| PLG  | Polgahawela | 75 km |
| PDA  | Peradeniya Junction | 116 km |
| GPL  | Gampola | 127 km |
| NWP  | Nawalapitiya | 140 km |
| HTN  | Hatton | 173 km |
| NOA  | Nanu Oya | 201 km |
| HPT  | Haputale | 231 km |
| BDA  | Bandarawela | 242 km |
| ELL  | Ella | 262 km |
| BAD  | Badulla | 282 km |

---

## Models

| | Model 1 (RF) | Model 2 (GB) |
|---|---|---|
| Algorithm | Random Forest | Gradient Boosting |
| Target | Base segment duration | Weather-adjusted duration |
| Weather input | No | Yes |
| Features | 8 | 13 |

**Weather floor multipliers** (minimum delay guarantee regardless of model output):

| Condition | Multiplier |
|-----------|------------|
| Clear | 1.00× |
| Partly Cloudy | 1.02× |
| Cloudy | 1.05× |
| Light Rain | 1.10× |
| Moderate Rain | 1.18× |
| Heavy Rain | 1.30× |
| Thunderstorm | 1.50× |

---

Then re-run `python train.py` to retrain on real data.
