"""
Predict the Italian Grand Prix (Monza) 2026 — Round 13.

Steps:
1. Fetch missing race results for rounds 10-12 and append to the 2026 CSV
2. Fetch missing qualifying results for rounds 10-12
3. Run the prediction pipeline for Round 13 using live qualifying data
4. Print the predicted finishing order
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import fastf1

fastf1.Cache.enable_cache('data/cache')

YEAR = 2026
EVENT = "Italian Grand Prix"  # Monza
save_dir = Path('data/raw')

# ─────────────────────────────────────────────────────────────
# STEP 1: Fetch missing race + qualifying results (rounds 10-12)
# ─────────────────────────────────────────────────────────────

race_csv = save_dir / f'race_results_{YEAR}.csv'
qual_csv = save_dir / f'qualifying_results_{YEAR}.csv'

existing_race = pd.read_csv(race_csv)
existing_qual = pd.read_csv(qual_csv)

existing_race_rounds = set(existing_race['RoundNumber'].unique())
existing_qual_rounds = set(existing_qual['RoundNumber'].unique())

schedule = fastf1.get_event_schedule(YEAR)
ROUND_NUMBER = int(schedule.loc[schedule["EventName"] == EVENT, "RoundNumber"].iloc[0])
print(f"Predicting: {EVENT} {YEAR}, Round {ROUND_NUMBER}")

# Fetch any missing rounds BEFORE this race
missing_race_rounds = [r for r in range(1, ROUND_NUMBER) if r not in existing_race_rounds]
missing_qual_rounds = [r for r in range(1, ROUND_NUMBER) if r not in existing_qual_rounds]

if missing_race_rounds:
    print(f"\nFetching missing RACE results for rounds: {missing_race_rounds}")
    new_race_frames = []
    for rnd in missing_race_rounds:
        event_row = schedule[schedule['RoundNumber'] == rnd].iloc[0]
        event_name = event_row['EventName']
        try:
            session = fastf1.get_session(YEAR, rnd, 'R')
            session.load(telemetry=False, weather=False, messages=False)
            results = session.results.copy()
            results['Year'] = YEAR
            results['EventName'] = event_name
            results['RoundNumber'] = rnd
            new_race_frames.append(results)
            print(f"  [OK] Round {rnd}: {event_name}")
        except Exception as e:
            print(f"  [FAIL] Round {rnd}: {event_name} - {e}")

    if new_race_frames:
        new_race_df = pd.concat(new_race_frames, ignore_index=True)
        updated_race = pd.concat([existing_race, new_race_df], ignore_index=True)
        updated_race.to_csv(race_csv, index=False)
        print(f"  Updated {race_csv} ({len(updated_race)} total rows)")
        existing_race = updated_race
else:
    print("All race results up to date.")

if missing_qual_rounds:
    print(f"\nFetching missing QUALIFYING results for rounds: {missing_qual_rounds}")
    new_qual_frames = []
    for rnd in missing_qual_rounds:
        event_row = schedule[schedule['RoundNumber'] == rnd].iloc[0]
        event_name = event_row['EventName']
        try:
            session = fastf1.get_session(YEAR, rnd, 'Q')
            session.load(telemetry=False, weather=False, messages=False)
            results = session.results.copy()
            results['Year'] = YEAR
            results['EventName'] = event_name
            results['RoundNumber'] = rnd
            new_qual_frames.append(results)
            print(f"  [OK] Round {rnd}: {event_name} (Qualifying)")
        except Exception as e:
            print(f"  [FAIL] Round {rnd}: {event_name} (Qualifying) - {e}")

    if new_qual_frames:
        new_qual_df = pd.concat(new_qual_frames, ignore_index=True)
        updated_qual = pd.concat([existing_qual, new_qual_df], ignore_index=True)
        updated_qual.to_csv(qual_csv, index=False)
        print(f"  Updated {qual_csv} ({len(updated_qual)} total rows)")
else:
    print("All qualifying results up to date.")


# ─────────────────────────────────────────────────────────────
# STEP 2: Fetch today's qualifying results for Monza
# ─────────────────────────────────────────────────────────────

print(f"\nLoading qualifying data for {EVENT}...")
quali_session = fastf1.get_session(YEAR, EVENT, "Q")
quali_session.load()

quali_today = quali_session.results[["Abbreviation", "TeamName", "Position", "Q1", "Q2", "Q3"]].copy()
quali_today = quali_today.rename(columns={"Position": "quali_position"})

for col in ["Q1", "Q2", "Q3"]:
    quali_today[col] = pd.to_timedelta(quali_today[col]).dt.total_seconds()
quali_today["best_quali_time"] = quali_today[["Q1", "Q2", "Q3"]].min(axis=1)
pole_time = quali_today["best_quali_time"].min()
quali_today["quali_gap_to_pole"] = quali_today["best_quali_time"] - pole_time

quali_today["GridPosition"] = quali_today["quali_position"]

# ── GRID PENALTY OVERRIDES ──────────────────────────────────
# Piastri: 3-place grid penalty (P3 -> P6)
# Antonelli, Lawson, Albon: start from back of grid (engine penalties)

BACK_OF_GRID = ["ANT", "LAW", "ALB"]
PLACE_PENALTIES = {"PIA": 3}  # driver: number of places to drop

# Step 1 — apply place-drop penalties (e.g. PIA: P3 + 3 = P6)
for driver, drop in PLACE_PENALTIES.items():
    mask = quali_today["Abbreviation"] == driver
    quali_today.loc[mask, "GridPosition"] = quali_today.loc[mask, "quali_position"] + drop

# Step 2 — mark back-of-grid drivers with a very high position
for driver in BACK_OF_GRID:
    mask = quali_today["Abbreviation"] == driver
    # Use 100 + quali_position so they sort at the back in qualifying order
    quali_today.loc[mask, "GridPosition"] = 100 + quali_today.loc[mask, "quali_position"].values[0]

# Step 3 — re-rank to get the actual starting grid (1, 2, 3, ... 22)
quali_today = quali_today.sort_values("GridPosition").reset_index(drop=True)
quali_today["GridPosition"] = range(1, len(quali_today) + 1)

print(f"Got {len(quali_today)} drivers from today's qualifying session")
print("\nGrid Penalties Applied:")
for d, p in PLACE_PENALTIES.items():
    print(f"  {d}: +{p} place penalty")
for d in BACK_OF_GRID:
    print(f"  {d}: back of grid (engine penalty)")

print("\nActual Starting Grid (after penalties):")
print(quali_today[["Abbreviation", "TeamName", "quali_position", "GridPosition"]].rename(
    columns={"quali_position": "Quali", "GridPosition": "Grid"}).to_string(index=False))


# ─────────────────────────────────────────────────────────────
# STEP 3: Build features (same logic as predict_race.py)
# ─────────────────────────────────────────────────────────────

seasons = [2022, 2023, 2024, 2025, 2026]
race_frames = [pd.read_csv(f"data/raw/race_results_{y}.csv") for y in seasons]
all_races = pd.concat(race_frames, ignore_index=True)
all_races["is_stub"] = False

stub_rows = quali_today[["Abbreviation", "TeamName", "GridPosition"]].copy()
stub_rows["Year"] = YEAR
stub_rows["RoundNumber"] = ROUND_NUMBER
stub_rows["EventName"] = EVENT
stub_rows["Position"] = np.nan
stub_rows["Status"] = np.nan
stub_rows["Points"] = np.nan
stub_rows["is_stub"] = True

combined = pd.concat([all_races, stub_rows], ignore_index=True)
combined = combined.sort_values(["Year", "RoundNumber", "Position"]).reset_index(drop=True)
combined = combined[combined["Position"].notna() | combined["is_stub"]].copy()
combined["Position"] = combined["Position"].astype(float)
combined["GridPosition"] = combined["GridPosition"].fillna(20).astype(int)

finished_pattern = combined["Status"].str.contains(r"Finished|\+\d+ Lap", na=False, regex=True)
combined["is_dnf"] = (~finished_pattern).astype(int)

combined["race_id"] = combined["Year"].astype(str) + "_" + combined["RoundNumber"].astype(str)
race_order = (
    combined[["Year", "RoundNumber", "race_id"]]
    .drop_duplicates().sort_values(["Year", "RoundNumber"]).reset_index(drop=True)
)
race_order["global_race_num"] = range(len(race_order))
combined = combined.merge(race_order[["race_id", "global_race_num"]], on="race_id")

combined = combined.sort_values(["Abbreviation", "global_race_num"]).reset_index(drop=True)

combined["driver_avg_finish_5"] = combined.groupby("Abbreviation")["Position"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean())
combined["driver_avg_finish_3"] = combined.groupby("Abbreviation")["Position"].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean())
combined["driver_season_avg"] = combined.groupby(["Abbreviation", "Year"])["Position"].transform(
    lambda x: x.shift(1).expanding().mean())
combined["driver_race_count"] = combined.groupby("Abbreviation")["Position"].transform(
    lambda x: x.shift(1).expanding().count())
combined["driver_dnf_rate"] = combined.groupby("Abbreviation")["is_dnf"].transform(
    lambda x: x.shift(1).expanding().mean())

combined["team_avg_finish_5"] = combined.groupby("TeamName")["Position"].transform(
    lambda x: x.shift(1).rolling(10, min_periods=2).mean())
combined["team_dnf_rate"] = combined.groupby("TeamName")["is_dnf"].transform(
    lambda x: x.shift(1).expanding().mean())
combined["team_season_points"] = combined.groupby(["TeamName", "Year"])["Points"].transform(
    lambda x: x.shift(1).expanding().sum())

combined["driver_track_avg"] = combined.groupby(["Abbreviation", "EventName"])["Position"].transform(
    lambda x: x.shift(1).expanding().mean())
combined["team_track_avg"] = combined.groupby(["TeamName", "EventName"])["Position"].transform(
    lambda x: x.shift(1).expanding().mean())

max_round_per_year = combined.groupby("Year")["RoundNumber"].transform("max")
combined["season_progress"] = combined["RoundNumber"] / max_round_per_year
combined["driver_avg_positions_gained"] = (
    combined.groupby("Abbreviation")
    .apply(lambda g: (g["GridPosition"] - g["Position"]).shift(1).expanding().mean(), include_groups=False)
    .reset_index(level=0, drop=True)
)

quali_lookup = quali_today[["Abbreviation", "quali_position", "best_quali_time", "quali_gap_to_pole"]].copy()
quali_lookup["Year"] = YEAR
quali_lookup["RoundNumber"] = ROUND_NUMBER
combined = combined.merge(
    quali_lookup, on=["Abbreviation", "Year", "RoundNumber"], how="left", suffixes=("", "_new")
)
for c in ["quali_position", "best_quali_time", "quali_gap_to_pole"]:
    if f"{c}_new" in combined.columns:
        combined[c] = combined[c].fillna(combined[f"{c}_new"])
        combined = combined.drop(columns=[f"{c}_new"])


# ─────────────────────────────────────────────────────────────
# STEP 4: Predict
# ─────────────────────────────────────────────────────────────

tomorrow = combined[combined["is_stub"]].copy()
print(f"\nBuilt features for {len(tomorrow)} drivers in the race")

model = joblib.load("models/best_model.pkl")
imputer = joblib.load("models/imputer.pkl")
feature_names = joblib.load("models/feature_names.pkl")

X = tomorrow[feature_names]
X_imputed = imputer.transform(X)
tomorrow["predicted_position"] = model.predict(X_imputed)

ALPHA = 0.5
tomorrow["blended_prediction"] = (
    ALPHA * tomorrow["predicted_position"] + (1 - ALPHA) * tomorrow["GridPosition"]
)

result = tomorrow.sort_values("blended_prediction").reset_index(drop=True)
result["predicted_rank"] = range(1, len(result) + 1)

print("\n" + "=" * 65)
print(f"  PREDICTED FINISHING ORDER — {EVENT} {YEAR} (Monza)")
print("=" * 65)
print(result[["predicted_rank", "Abbreviation", "TeamName", "GridPosition",
              "blended_prediction"]].rename(columns={
    "predicted_rank": "Pos",
    "Abbreviation": "Driver",
    "TeamName": "Team",
    "GridPosition": "Grid",
    "blended_prediction": "Predicted"
}).to_string(index=False))
print("=" * 65)

# Save results for the LinkedIn post generator
result.to_csv("data/processed/monza_2026_prediction.csv", index=False)
print("\nPrediction saved to data/processed/monza_2026_prediction.csv")
