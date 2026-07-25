"""
Phase 5 (new — not yet in the repo): Predict an UPCOMING race using the
already-trained models from Phase 4.

Run this AFTER qualifying has finished, BEFORE lights-out on race day.

WHY this can't just be "re-run feature_engineering.py": that file's step 3
does `all_races.dropna(subset=["Position"]).copy()` right after loading —
since tomorrow's race has no finishing Position yet, that line would
silently DELETE tomorrow's row before any features get built for it.
This script marks the new row as a "stub" so it survives that step, then
removes the stub-only marker before handing the row to the model.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import fastf1


# 1. CONFIGURE which race you're predicting

YEAR = 2026
EVENT = "Hungarian Grand Prix"          # Hungary

# Get the correct round number automatically instead of hardcoding it
schedule = fastf1.get_event_schedule(YEAR)
ROUND_NUMBER = int(schedule.loc[schedule["EventName"] == EVENT, "RoundNumber"].iloc[0])
print(f"Predicting: {EVENT} {YEAR}, Round {ROUND_NUMBER}")


# 2. Fetch TODAY's actual qualifying results

quali_session = fastf1.get_session(YEAR, EVENT, "Q")
quali_session.load()

quali_today = quali_session.results[["Abbreviation", "TeamName", "Position", "Q1", "Q2", "Q3"]].copy()
quali_today = quali_today.rename(columns={"Position": "quali_position"})

for col in ["Q1", "Q2", "Q3"]:
    quali_today[col] = pd.to_timedelta(quali_today[col]).dt.total_seconds()
quali_today["best_quali_time"] = quali_today[["Q1", "Q2", "Q3"]].min(axis=1)
pole_time = quali_today["best_quali_time"].min()
quali_today["quali_gap_to_pole"] = quali_today["best_quali_time"] - pole_time

# GridPosition normally equals quali position -- BUT check for any announced
# grid penalties (engine change, gearbox, unsafe release, etc.) and override
# manually here if needed, e.g.:
# quali_today.loc[quali_today["Abbreviation"] == "VER", "GridPosition"] = 15
quali_today["GridPosition"] = quali_today["quali_position"]

print(f"Got {len(quali_today)} drivers from today's qualifying session")


# 3. Load ALL historical race results and append a "stub" row for
#    tomorrow's race -- Position is unknown (that's what we predict)

seasons = [2022, 2023, 2024, 2025, 2026]
race_frames = [pd.read_csv(f"data/raw/race_results_{y}.csv") for y in seasons]
all_races = pd.concat(race_frames, ignore_index=True)
all_races["is_stub"] = False   # every real historical row is NOT a stub

stub_rows = quali_today[["Abbreviation", "TeamName", "GridPosition"]].copy()
stub_rows["Year"] = YEAR
stub_rows["RoundNumber"] = ROUND_NUMBER
stub_rows["EventName"] = EVENT
stub_rows["Position"] = np.nan     # <-- unknown, this is the target we predict
stub_rows["Status"] = np.nan
stub_rows["Points"] = np.nan
stub_rows["is_stub"] = True

combined = pd.concat([all_races, stub_rows], ignore_index=True)


# 4. Re-run feature_engineering.py's logic on `combined`, but protect
#    stub rows from the dropna/astype(int) steps that would kill them

combined = combined.sort_values(["Year", "RoundNumber", "Position"]).reset_index(drop=True)

# ORIGINAL: all_races.dropna(subset=["Position"]).copy()
# FIX: keep a row if it has a real Position OR it's our stub row
combined = combined[combined["Position"].notna() | combined["is_stub"]].copy()

# ORIGINAL: all_races["Position"] = all_races["Position"].astype(int)
# FIX: keep Position as float so NaN (the stub row) doesn't crash the cast
combined["Position"] = combined["Position"].astype(float)
combined["GridPosition"] = combined["GridPosition"].fillna(20).astype(int)

finished_pattern = combined["Status"].str.contains(r"Finished|\+\d+ Lap", na=False, regex=True)
combined["is_dnf"] = (~finished_pattern).astype(int)
# note: the stub row's Status is NaN -> is_dnf gets set to 1 here, but that's
# harmless: is_dnf is only ever used to compute OTHER rows' dnf-rate history,
# never fed into the model as a feature for the row itself.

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

# merge in today's real quali_position / best_quali_time / quali_gap_to_pole
# for the stub rows specifically (historical rows already have these merged
# in from data/raw/qualifying_results_*.csv the same way feature_engineering.py does it --
# add that merge here too if you need historical quali_gap_to_pole recomputed)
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


# 5. Pull out just tomorrow's rows

tomorrow = combined[combined["is_stub"]].copy()
print(f"\nBuilt features for {len(tomorrow)} drivers in tomorrow's race")


# 6. Load the saved model pipeline and predict
model = joblib.load("models/best_model.pkl")
imputer = joblib.load("models/imputer.pkl")
feature_names = joblib.load("models/feature_names.pkl")   # column order matters!

X = tomorrow[feature_names]
X_imputed = imputer.transform(X)
tomorrow["predicted_position"] = model.predict(X_imputed)

# Optional: blend with grid position for robustness, same idea as Phase 4.
# The exact tuned alpha from your training run wasn't saved to disk (only
# printed to console) -- 0.7 is a reasonable default; adjust if you recall
# the value your training run picked.
ALPHA = 0.5
tomorrow["blended_prediction"] = (
    ALPHA * tomorrow["predicted_position"] + (1 - ALPHA) * tomorrow["GridPosition"]
)

# 7. Rank and print the predicted finishing order
result = tomorrow.sort_values("blended_prediction").reset_index(drop=True)
result["predicted_rank"] = range(1, len(result) + 1)

print("\n" + "=" * 60)
print(f"PREDICTED FINISHING ORDER — {EVENT} {YEAR}")
print("=" * 60)
print(result[["predicted_rank", "Abbreviation", "TeamName", "GridPosition",
              "predicted_position", "blended_prediction"]].to_string(index=False))