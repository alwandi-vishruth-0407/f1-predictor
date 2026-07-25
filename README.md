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

## Latest Prediction — Hungarian Grand Prix 2026 (Round 11)

Predicted finishing order generated after qualifying on 2026-07-25:

| Pos | Driver | Team | Grid | Predicted |
|-----|--------|------|------|-----------|
| 1 | HAM | Ferrari | 2 | 3.04 |
| 2 | NOR | McLaren | 1 | 3.37 |
| 3 | LEC | Ferrari | 3 | 4.11 |
| 4 | ANT | Mercedes | 4 | 4.57 |
| 5 | PIA | McLaren | 5 | 6.25 |
| 6 | VER | Red Bull Racing | 6 | 6.57 |
| 7 | RUS | Mercedes | 7 | 6.89 |
| 8 | HAD | Red Bull Racing | 8 | 8.41 |
| 9 | LIN | Racing Bulls | 9 | 10.23 |
| 10 | LAW | Racing Bulls | 11 | 11.45 |
| 11 | HUL | Audi | 10 | 11.86 |
| 12 | GAS | Alpine | 12 | 12.67 |
| 13 | COL | Alpine | 13 | 13.18 |
| 14 | BOR | Audi | 14 | 13.56 |
| 15 | OCO | Haas F1 Team | 15 | 14.94 |
| 16 | ALO | Aston Martin | 16 | 15.31 |
| 17 | BEA | Haas F1 Team | 17 | 16.33 |
| 18 | SAI | Williams | 18 | 16.57 |
| 19 | ALB | Williams | 19 | 17.56 |
| 20 | STR | Aston Martin | 20 | 17.73 |
| 21 | BOT | Cadillac | 21 | 18.52 |
| 22 | PER | Cadillac | 22 | 18.87 |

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
