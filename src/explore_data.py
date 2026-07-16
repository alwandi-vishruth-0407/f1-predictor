"""
Phase 2: Data Exploration
Loads all collected race and qualifying data, runs quality checks,
computes key statistics, and saves charts to data/processed/.

Run from the f1-predictor root:
    python src/explore_data.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from pathlib import Path

# make sure the output folder exists before we try saving anything
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ------------------------------------------------------------------ #
#  1. Load and combine every season into one table                    #
# ------------------------------------------------------------------ #

seasons = [2022, 2023, 2024, 2025, 2026]

race_frames = [pd.read_csv(f"data/raw/race_results_{y}.csv") for y in seasons]
all_races = pd.concat(race_frames, ignore_index=True)

qual_frames = [pd.read_csv(f"data/raw/qualifying_results_{y}.csv") for y in seasons]
all_quali = pd.concat(qual_frames, ignore_index=True)

print(f"Race data loaded: {all_races.shape[0]} rows across {all_races['Year'].nunique()} seasons")
print(f"Qualifying data loaded: {all_quali.shape[0]} rows\n")


# ------------------------------------------------------------------ #
#  2. Data quality checks                                             #
# ------------------------------------------------------------------ #

print("=" * 55)
print("DATA QUALITY REPORT")
print("=" * 55)

# show how many missing values each column has
missing = all_races.isnull().sum()
missing_cols = missing[missing > 0]
if len(missing_cols) > 0:
    print("\nColumns with missing values:")
    for col, count in missing_cols.items():
        pct = count / len(all_races) * 100
        print(f"  {col}: {count} missing ({pct:.1f}%)")
else:
    print("\nNo missing values found.")

# basic sanity check on value ranges
print(f"\nSeasons covered: {sorted(all_races['Year'].unique())}")
print(f"Unique drivers:  {all_races['Abbreviation'].nunique()}")
print(f"Unique teams:    {all_races['TeamName'].nunique()}")
print(f"Unique tracks:   {all_races['EventName'].nunique()}")

total_race_weekends = all_races.groupby(["Year", "RoundNumber"]).ngroups
print(f"Total race weekends: {total_race_weekends}")

# check for unexpected duplicates (same driver appearing twice in one race)
dupes = all_races.duplicated(subset=["Abbreviation", "Year", "RoundNumber"]).sum()
if dupes > 0:
    print(f"\nWARNING: {dupes} duplicate driver-race entries found!")
else:
    print("\nNo duplicate entries. Data looks clean.")


# ------------------------------------------------------------------ #
#  3. Question 1: How often does pole position win?                   #
# ------------------------------------------------------------------ #

print("\n" + "=" * 55)
print("ANALYSIS")
print("=" * 55)

pole_results = all_races[all_races["GridPosition"] == 1].copy()
pole_wins = (pole_results["Position"] == 1).sum()
total_races = len(pole_results)

print(f"\nPole to win conversion: {pole_wins}/{total_races} ({pole_wins/total_races:.1%})")

# break it down by season to see if the trend is changing
print("\nPole win rate by season:")
for year in sorted(all_races["Year"].unique()):
    year_poles = pole_results[pole_results["Year"] == year]
    if len(year_poles) == 0:
        continue
    wins = (year_poles["Position"] == 1).sum()
    total = len(year_poles)
    print(f"  {year}: {wins}/{total} ({wins/total:.0%})")


# ------------------------------------------------------------------ #
#  4. Question 2: Grid vs finish correlation (Spearman)               #
# ------------------------------------------------------------------ #

valid = all_races.dropna(subset=["GridPosition", "Position"])
overall_corr, overall_p = spearmanr(valid["GridPosition"], valid["Position"])
print(f"\nOverall grid to finish Spearman correlation: {overall_corr:.3f} (p={overall_p:.2e})")

print("\nSpearman correlation by season:")
for year in sorted(all_races["Year"].unique()):
    year_data = valid[valid["Year"] == year]
    if len(year_data) < 10:
        continue
    corr, _ = spearmanr(year_data["GridPosition"], year_data["Position"])
    print(f"  {year}: {corr:.3f}")


# ------------------------------------------------------------------ #
#  5. Question 3: Team performance across seasons                     #
# ------------------------------------------------------------------ #

print("\nAverage finishing position by team and season (lower is better):")
team_perf = all_races.groupby(["TeamName", "Year"])["Position"].mean().unstack("Year")
team_perf["overall"] = all_races.groupby("TeamName")["Position"].mean()
team_perf = team_perf.sort_values("overall")
print(team_perf.round(1).to_string())


# ------------------------------------------------------------------ #
#  6. Question 4: DNF rates                                          #
# ------------------------------------------------------------------ #

# a status of "Finished", "+1 Lap", "+2 Laps" etc means the driver
# completed the race. anything else (collision, engine, gearbox...) is a DNF.
finished_statuses = all_races["Status"].str.contains(
    r"Finished|\+\d+ Lap", na=False, regex=True
)
all_races["is_dnf"] = ~finished_statuses

overall_dnf = all_races["is_dnf"].mean()
print(f"\nOverall DNF rate: {overall_dnf:.1%}")

print("\nDNF rate by team (sorted worst to best):")
team_dnf = all_races.groupby("TeamName")["is_dnf"].mean().sort_values(ascending=False)
for team, rate in team_dnf.items():
    print(f"  {team}: {rate:.1%}")

print("\nDrivers with highest DNF rate (min 20 races):")
driver_counts = all_races.groupby("Abbreviation")["is_dnf"].agg(["mean", "count"])
driver_counts = driver_counts[driver_counts["count"] >= 20].sort_values("mean", ascending=False)
for driver, row in driver_counts.head(10).iterrows():
    print(f"  {driver}: {row['mean']:.1%} ({int(row['count'])} races)")


# ------------------------------------------------------------------ #
#  7. Question 5: Track specialists                                   #
# ------------------------------------------------------------------ #

print("\nBest driver-track combinations (min 3 appearances):")
driver_track = all_races.groupby(["Abbreviation", "EventName"])["Position"].agg(["mean", "count"])
specialists = driver_track[driver_track["count"] >= 3].sort_values("mean")
print(specialists.head(15).round(1).to_string())


# ------------------------------------------------------------------ #
#  8. Question 6: 2026 regulation impact                              #
# ------------------------------------------------------------------ #

print("\nTeam rankings comparison (2025 vs 2026):")
for year in [2025, 2026]:
    year_data = all_races[all_races["Year"] == year]
    team_avg = year_data.groupby("TeamName")["Position"].mean().sort_values()
    print(f"\n  {year}:")
    for rank, (team, avg) in enumerate(team_avg.items(), 1):
        print(f"    {rank}. {team}: {avg:.1f}")

# compare grid-to-finish correlation in new regs vs old
pre_2026 = valid[valid["Year"] < 2026]
post_2026 = valid[valid["Year"] == 2026]
if len(post_2026) > 10:
    pre_corr, _ = spearmanr(pre_2026["GridPosition"], pre_2026["Position"])
    post_corr, _ = spearmanr(post_2026["GridPosition"], post_2026["Position"])
    print(f"\nGrid prediction strength: pre-2026 = {pre_corr:.3f}, 2026 = {post_corr:.3f}")


# ------------------------------------------------------------------ #
#  9. Positions gained / lost distribution                            #
# ------------------------------------------------------------------ #

plot_data = all_races.dropna(subset=["GridPosition", "Position"]).copy()
plot_data["positions_gained"] = plot_data["GridPosition"] - plot_data["Position"]

avg_gain = plot_data["positions_gained"].mean()
std_gain = plot_data["positions_gained"].std()
print(f"\nPositions gained stats: mean={avg_gain:.2f}, std={std_gain:.2f}")


# ------------------------------------------------------------------ #
#  10. Generate charts                                                #
# ------------------------------------------------------------------ #

print("\nGenerating charts...")

# Chart 1: Grid vs Finish scatter
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(
    plot_data["GridPosition"], plot_data["Position"],
    alpha=0.08, s=12, c="#2c3e50"
)
ax.plot([1, 22], [1, 22], "r--", linewidth=1.5, label="perfect prediction")
ax.set_xlabel("Grid Position")
ax.set_ylabel("Finish Position")
ax.set_title(f"Grid vs Finish Position (Spearman = {overall_corr:.3f})")
ax.legend()
ax.set_xlim(0, 23)
ax.set_ylim(0, 23)
plt.tight_layout()
plt.savefig(output_dir / "grid_vs_finish.png", dpi=150)
plt.close()
print("  Saved grid_vs_finish.png")


# Chart 2: Positions gained distribution
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(
    plot_data["positions_gained"],
    bins=range(-20, 21),
    edgecolor="black", linewidth=0.3, alpha=0.7, color="#3498db"
)
ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
ax.set_xlabel("Positions Gained (positive = improved)")
ax.set_ylabel("Count")
ax.set_title("Distribution of Positions Gained/Lost")
plt.tight_layout()
plt.savefig(output_dir / "positions_gained.png", dpi=150)
plt.close()
print("  Saved positions_gained.png")


# Chart 3: Team performance over seasons
top_teams = all_races["TeamName"].value_counts().head(6).index.tolist()
team_year_avg = (
    all_races[all_races["TeamName"].isin(top_teams)]
    .groupby(["Year", "TeamName"])["Position"]
    .mean()
    .unstack()
)

fig, ax = plt.subplots(figsize=(10, 6))
for team in team_year_avg.columns:
    ax.plot(team_year_avg.index, team_year_avg[team], marker="o", linewidth=2, label=team)
ax.set_xlabel("Season")
ax.set_ylabel("Average Finishing Position (lower = better)")
ax.set_title("Team Performance Across Seasons")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
ax.invert_yaxis()
ax.set_xticks(sorted(all_races["Year"].unique()))
plt.tight_layout()
plt.savefig(output_dir / "team_performance.png", dpi=150)
plt.close()
print("  Saved team_performance.png")


# Chart 4: Spearman per race (how predictable is each race)
race_correlations = []
for (year, rnd), group in all_races.groupby(["Year", "RoundNumber"]):
    grp = group.dropna(subset=["GridPosition", "Position"])
    if len(grp) >= 5:
        corr, _ = spearmanr(grp["GridPosition"], grp["Position"])
        race_correlations.append({
            "year": year,
            "round": rnd,
            "event": grp["EventName"].iloc[0],
            "spearman": corr
        })

corr_df = pd.DataFrame(race_correlations)

fig, ax = plt.subplots(figsize=(12, 5))
palette = {2022: "#e74c3c", 2023: "#3498db", 2024: "#2ecc71", 2025: "#f39c12", 2026: "#9b59b6"}
for year in sorted(corr_df["year"].unique()):
    subset = corr_df[corr_df["year"] == year]
    ax.scatter(
        subset["round"], subset["spearman"],
        label=str(year), color=palette.get(year, "gray"), s=40, alpha=0.7
    )
mean_corr = corr_df["spearman"].mean()
ax.axhline(y=mean_corr, color="red", linestyle="--", linewidth=1, label=f"average ({mean_corr:.2f})")
ax.set_xlabel("Round Number")
ax.set_ylabel("Spearman (Grid vs Finish)")
ax.set_title("How Predictable Is Each Race?")
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / "spearman_per_race.png", dpi=150)
plt.close()
print("  Saved spearman_per_race.png")


# ------------------------------------------------------------------ #
#  11. Baseline: "predict finish = grid position"                     #
# ------------------------------------------------------------------ #

print("\n" + "=" * 55)
print("BASELINE RESULTS")
print("=" * 55)

baseline_scores = corr_df["spearman"].tolist()
avg_baseline = sum(baseline_scores) / len(baseline_scores)

print(f"\nBaseline predictor: 'finish position = grid position'")
print(f"Average Spearman across {len(baseline_scores)} races: {avg_baseline:.3f}")
print(f"Best race for baseline:  {max(baseline_scores):.3f}")
print(f"Worst race for baseline: {min(baseline_scores):.3f}")
print(f"\nThe ML model needs to beat: {avg_baseline:.3f}")

# show the most and least predictable races
print("\nMost unpredictable races:")
for _, row in corr_df.nsmallest(5, "spearman").iterrows():
    print(f"  {row['year']} {row['event']}: {row['spearman']:.3f}")

print("\nMost predictable races:")
for _, row in corr_df.nlargest(5, "spearman").iterrows():
    print(f"  {row['year']} {row['event']}: {row['spearman']:.3f}")

print("\nPhase 2 complete. Charts saved to data/processed/")
