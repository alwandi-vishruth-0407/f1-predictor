# Formula 1 Race Predictor

An end-to-end machine learning pipeline that predicts Formula 1 race finishing positions using historical telemetry, qualifying data, and driver/team form. 

Built in Python, this project fetches real-world data from the FastF1 API, engineers time-series features with strict data leakage prevention, and trains an ensemble model to forecast race outcomes.

## Project Overview

Predicting a Formula 1 race is an ordinal ranking problem. A driver's finishing position depends on their starting grid position, team performance, historical reliability, and track-specific history. 

This pipeline models these dynamics through the following stages:
1. **Data Collection:** Interfacing with the FastF1 API to ingest race and qualifying data across multiple seasons (2022-2026).
2. **Exploratory Data Analysis (EDA):** Analyzing the correlation between grid position and finish (baseline Spearman correlation of 0.65), identifying team performance trajectories, and calculating DNF (Did Not Finish) rates.
3. **Feature Engineering:** Building rolling-window features (e.g., driver_avg_finish_5, team_season_points) using strict shift operations to prevent future data leakage.
4. **Model Training:** Training Random Forest and Gradient Boosting models, evaluated using per-race Spearman Rank Correlation on a strict chronological split (train on 2022-2024, test on 2025-2026).
5. **Prediction Blending:** Combining the ML model's output with the raw grid position as an anchor to improve robustness against regulation changes.

## Repository Structure

```text
f1-predictor/
├── src/
│   ├── data_fetcher.py          # API ingestion script with rate limiting handling
│   ├── explore_data.py          # EDA, correlation analysis, and data visualization
│   ├── feature_engineering.py   # Rolling windows, track history, and data merges
│   ├── train_model.py           # Model training, evaluation, and blending
│   └── predict_race.py          # Race-day prediction using live qualifying data
├── data/
│   ├── raw/                     # Raw CSVs from FastF1 (git-ignored)
│   └── processed/               # Engineered features and generated charts
├── models/                      # Serialized .pkl ML models (git-ignored)
├── check_data.py                # Utility to verify dataset integrity
└── requirements.txt             # Python dependencies
```

## Latest Prediction — Italian Grand Prix 2026 (Round 13, Monza)

Predicted finishing order generated after qualifying on 2026-09-06.

**Grid penalties applied:** Piastri +3 places, Antonelli/Lawson/Albon start from back of grid (engine penalties).

| Pos | Driver | Team | Grid | Predicted |
|-----|--------|------|------|-----------|
| 1 | LEC | Ferrari | 3 | 3.69 |
| 2 | RUS | Mercedes | 2 | 3.76 |
| 3 | GAS | Alpine | 1 | 4.06 |
| 4 | HAM | Ferrari | 4 | 4.63 |
| 5 | PIA | McLaren | 5 | 5.36 |
| 6 | VER | Red Bull Racing | 6 | 6.46 |
| 7 | NOR | McLaren | 8 | 6.74 |
| 8 | COL | Alpine | 7 | 8.64 |
| 9 | LIN | Racing Bulls | 9 | 9.75 |
| 10 | BOR | Audi | 10 | 10.91 |
| 11 | ANT | Mercedes | 20 | 12.16 |
| 12 | BEA | Haas F1 Team | 11 | 12.37 |
| 13 | HUL | Audi | 12 | 12.46 |
| 14 | SAI | Williams | 13 | 13.25 |
| 15 | OCO | Haas F1 Team | 14 | 14.54 |
| 16 | TSU | Racing Bulls | 15 | 14.72 |
| 17 | LAW | Red Bull Racing | 21 | 15.62 |
| 18 | BOT | Cadillac | 16 | 15.83 |
| 19 | PER | Cadillac | 17 | 16.24 |
| 20 | ALO | Aston Martin | 18 | 16.66 |
| 21 | STR | Aston Martin | 19 | 17.71 |
| 22 | ALB | Williams | 22 | 18.51 |

*The "Predicted" column is a 50/50 blend of the ML model output and grid position.*

## Technical Highlights

* **Evaluation Metric:** The pipeline uses Spearman Rank Correlation (calculated per-race, then averaged) rather than RMSE. The objective is to accurately predict the ordinal ranking of drivers within a single event, rather than the numerical gap between them.
* **Data Leakage Prevention:** F1 data is a time-series. Engineered features utilize `.shift(1).rolling()` and `.shift(1).expanding()` to guarantee the model only evaluates historical data available prior to a given race.
* **Time-Based Splitting:** The train/test split is strictly chronological. The model learns from the 2022-2024 regulation era and is tested on its ability to predict the subsequent 2025 and 2026 seasons.
* **Blended Ensemble:** The final predictor uses an alpha-blend combining the Random Forest output with the Qualifying Grid position, acting as a regularization technique that prevents the model from overfitting to past seasons.

## How to Run

1. **Clone and Install:**
   ```bash
   git clone https://github.com/yourusername/f1-predictor.git
   cd f1-predictor
   pip install -r requirements.txt
   ```

2. **Fetch Data:** 
   *Note: FastF1 imposes a 500 calls/hour rate limit. Fetch one season at a time by updating the seasons list in data_fetcher.py.*
   ```bash
   python src/data_fetcher.py
   ```

3. **Run Pipeline:**
   ```bash
   python src/explore_data.py
   python src/feature_engineering.py
   python src/train_model.py
   ```

4. **Predict a Race (after qualifying):**
   Update the `EVENT` variable in `src/predict_race.py` to match the upcoming race, then run:
   ```bash
   python src/predict_race.py
   ```
