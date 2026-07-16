"""
Transforms raw race and qualifying data into ML-ready features.
Every feature uses only information available BEFORE the race starts
to avoid data leakage.

"""

import pandas as pd
import numpy as np
from pathlib import Path

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)


#  1. Load and combine raw data                                       


seasons = [2022, 2023, 2024, 2025, 2026]

race_frames = [pd.read_csv(f"data/raw/race_results_{y}.csv") for y in seasons]
all_races = pd.concat(race_frames, ignore_index=True)

qual_frames = [pd.read_csv(f"data/raw/qualifying_results_{y}.csv") for y in seasons]
all_quali = pd.concat(qual_frames, ignore_index=True)

print(f"Loaded {len(all_races)} race rows, {len(all_quali)} qualifying rows")



#  2. Sort everything in chronological order                          
# sorting by year then round ensures the rolling calculations look backward in time correctly
all_races = all_races.sort_values(["Year", "RoundNumber", "Position"]).reset_index(drop=True)
all_quali = all_quali.sort_values(["Year", "RoundNumber", "Position"]).reset_index(drop=True)

#  3. Clean up the target variable and key columns                    
# drop rows where we do not know the finishing position
all_races = all_races.dropna(subset=["Position"]).copy()
all_races["Position"] = all_races["Position"].astype(int)
all_races["GridPosition"] = all_races["GridPosition"].fillna(20).astype(int)

# mark DNFs the same way we did in explore_data.py
finished_pattern = all_races["Status"].str.contains(
    r"Finished|\+\d+ Lap", na=False, regex=True
)
all_races["is_dnf"] = (~finished_pattern).astype(int)

print(f"After cleanup: {len(all_races)} rows, Position range: {all_races['Position'].min()} to {all_races['Position'].max()}")



#  4. Create a unique race identifier for grouping                    

# combining year and round gives us a unique key for each race weekend
all_races["race_id"] = all_races["Year"].astype(str) + "_" + all_races["RoundNumber"].astype(str)

# also create a global race order so we can compute rolling features
# across season boundaries (end of 2023 feeds into start of 2024)
race_order = (
    all_races[["Year", "RoundNumber", "race_id"]]
    .drop_duplicates()
    .sort_values(["Year", "RoundNumber"])
    .reset_index(drop=True)
)
race_order["global_race_num"] = range(len(race_order))
all_races = all_races.merge(race_order[["race_id", "global_race_num"]], on="race_id")



#  5. Driver rolling features (using only past data)                  


# sort by driver then chronological order so rolling works per driver
all_races = all_races.sort_values(["Abbreviation", "global_race_num"]).reset_index(drop=True)

# for each driver, compute their average finish over the last 5 races.
# shift(1) is critical: it excludes the current race from the calculation.
# without shift, we would be using the result we are trying to predict.
all_races["driver_avg_finish_5"] = (
    all_races.groupby("Abbreviation")["Position"]
    .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
)

# same idea but over the last 3 races (more recent, more reactive)
all_races["driver_avg_finish_3"] = (
    all_races.groupby("Abbreviation")["Position"]
    .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
)

# driver's overall average finish so far this season (expanding window)
all_races["driver_season_avg"] = (
    all_races.groupby(["Abbreviation", "Year"])["Position"]
    .transform(lambda x: x.shift(1).expanding().mean())
)

# how many races has this driver started (experience proxy)
all_races["driver_race_count"] = (
    all_races.groupby("Abbreviation")["Position"]
    .transform(lambda x: x.shift(1).expanding().count())
)

# driver's historical DNF rate
all_races["driver_dnf_rate"] = (
    all_races.groupby("Abbreviation")["is_dnf"]
    .transform(lambda x: x.shift(1).expanding().mean())
)

print("Driver rolling features created")


#  6. Team rolling features                                           

# average finish of both drivers on this team over last 5 races
# this captures "how fast is the car right now" regardless of driver
all_races["team_avg_finish_5"] = (
    all_races.groupby("TeamName")["Position"]
    .transform(lambda x: x.shift(1).rolling(10, min_periods=2).mean())
    # window of 10 because each race has 2 drivers per team,
    # so 10 entries = 5 race weekends
)

# team DNF rate (proxy for car reliability)
all_races["team_dnf_rate"] = (
    all_races.groupby("TeamName")["is_dnf"]
    .transform(lambda x: x.shift(1).expanding().mean())
)

# team's cumulative points this season
all_races["team_season_points"] = (
    all_races.groupby(["TeamName", "Year"])["Points"]
    .transform(lambda x: x.shift(1).expanding().sum())
)

print("Team rolling features created")



#  7. Track-specific features                                         


# driver's average finish at this specific track from past visits
all_races["driver_track_avg"] = (
    all_races.groupby(["Abbreviation", "EventName"])["Position"]
    .transform(lambda x: x.shift(1).expanding().mean())
)

# team's average finish at this specific track
all_races["team_track_avg"] = (
    all_races.groupby(["TeamName", "EventName"])["Position"]
    .transform(lambda x: x.shift(1).expanding().mean())
)

print("Track-specific features created")



#  8. Qualifying features                                             

# extract qualifying position and best qualifying time from the
# qualifying dataset, then merge into the race dataset

# the qualifying "Position" column is qualifying position (P1 = pole)
quali_features = all_quali[["Abbreviation", "Year", "RoundNumber", "Position", "Q1", "Q2", "Q3"]].copy()
quali_features = quali_features.rename(columns={"Position": "quali_position"})

# convert qualifying times from timedelta strings to seconds
for col in ["Q1", "Q2", "Q3"]:
    quali_features[col] = pd.to_timedelta(quali_features[col]).dt.total_seconds()

# best qualifying time is the last session they participated in
quali_features["best_quali_time"] = quali_features[["Q1", "Q2", "Q3"]].min(axis=1)

# gap to pole: how far off the fastest qualifier this driver was
# compute this per race
def compute_gap_to_pole(group):
    pole_time = group["best_quali_time"].min()
    group["quali_gap_to_pole"] = group["best_quali_time"] - pole_time
    return group

quali_features = quali_features.groupby(["Year", "RoundNumber"], group_keys=False).apply(compute_gap_to_pole, include_groups=False)

# merge qualifying data into race data
all_races = all_races.merge(
    quali_features[["Abbreviation", "Year", "RoundNumber", "quali_position",
                     "best_quali_time", "quali_gap_to_pole"]],
    on=["Abbreviation", "Year", "RoundNumber"],
    how="left"
)

# fill missing qualifying data (driver didn't qualify, pit lane start, etc)
all_races["quali_position"] = all_races["quali_position"].fillna(20)

print("Qualifying features merged")



#  9. Race context features                                           

# round number as fraction of season (0.0 = first race, 1.0 = last)
max_round_per_year = all_races.groupby("Year")["RoundNumber"].transform("max")
all_races["season_progress"] = all_races["RoundNumber"] / max_round_per_year

# how many positions the driver typically gains or loses
# (positive = they tend to overtake, negative = they tend to lose places)
all_races["driver_avg_positions_gained"] = (
    all_races.groupby("Abbreviation")
    .apply(lambda g: (g["GridPosition"] - g["Position"]).shift(1).expanding().mean(), include_groups=False)
    .reset_index(level=0, drop=True)
)

print("Context features created")



#  10. Select final feature set and save                              

# re-sort into chronological order for the final output
all_races = all_races.sort_values(["Year", "RoundNumber", "Position"]).reset_index(drop=True)

# columns we want for the ML model
feature_cols = [
    # identifiers (not used as features, but needed for grouping/evaluation)
    "Abbreviation", "TeamName", "Year", "RoundNumber", "EventName", "race_id",

    # target variable
    "Position",

    # features the model will use
    "GridPosition",
    "quali_position",
    "best_quali_time",
    "quali_gap_to_pole",
    "driver_avg_finish_5",
    "driver_avg_finish_3",
    "driver_season_avg",
    "driver_race_count",
    "driver_dnf_rate",
    "team_avg_finish_5",
    "team_dnf_rate",
    "team_season_points",
    "driver_track_avg",
    "team_track_avg",
    "season_progress",
    "driver_avg_positions_gained",
    "is_dnf",
]

# only keep columns that exist (some might not if data was missing)
existing_cols = [c for c in feature_cols if c in all_races.columns]
final_df = all_races[existing_cols].copy()

# drop rows where core features are all NaN (first race of dataset
# for each driver will have no historical features)
core_features = ["driver_avg_finish_5", "team_avg_finish_5"]
rows_before = len(final_df)
final_df = final_df.dropna(subset=core_features, how="all")
rows_after = len(final_df)
print(f"\nDropped {rows_before - rows_after} rows with no historical features (first appearances)")

# save the engineered dataset
final_df.to_csv(output_dir / "features.csv", index=False)
print(f"Saved {len(final_df)} rows x {len(final_df.columns)} columns to data/processed/features.csv")

# quick summary of the feature set
print(f"\n{'='*55}")
print("FEATURE SUMMARY")
print(f"{'='*55}")
print(f"\nTotal rows:    {len(final_df)}")
print(f"Total columns: {len(final_df.columns)}")
print(f"Seasons:       {sorted(final_df['Year'].unique())}")
print(f"Race weekends: {final_df['race_id'].nunique()}")

print("\nMissing values per feature:")
for col in existing_cols:
    missing = final_df[col].isnull().sum()
    if missing > 0:
        print(f"  {col}: {missing} ({missing/len(final_df)*100:.1f}%)")

print(f"\nFeature statistics:")
numeric_features = [c for c in existing_cols if c not in
                    ["Abbreviation", "TeamName", "Year", "RoundNumber",
                     "EventName", "race_id", "Position", "is_dnf"]]
print(final_df[numeric_features].describe().round(2).to_string())

print("\nPhase 3 complete.")
