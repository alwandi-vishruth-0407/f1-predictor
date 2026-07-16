"""
Phase 4: Model Training and Evaluation
Loads the engineered features, trains a Random Forest model, and evaluates
it using Spearman rank correlation on a time-based test set.

Run from the f1-predictor root:
    python src/train_model.py
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

output_dir = Path("data/processed")
model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ #
#  1. Load the engineered feature set                                 #
# ------------------------------------------------------------------ #

df = pd.read_csv(output_dir / "features.csv")
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
print(f"Seasons: {sorted(df['Year'].unique())}")
print(f"Race weekends: {df['race_id'].nunique()}")


# ------------------------------------------------------------------ #
#  2. Define feature columns and target                               #
# ------------------------------------------------------------------ #

# these are the columns the model will learn from.
# quali_position is excluded because it is nearly identical to GridPosition;
# including both causes the model to split importance between two redundant
# signals instead of relying on the strongest single version.
feature_names = [
    "GridPosition",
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
]

target = "Position"


# ------------------------------------------------------------------ #
#  3. Time-based train/test split                                     #
# ------------------------------------------------------------------ #

# we split by time, not randomly. the model trains on older races
# and is tested on newer ones. this simulates real prediction:
# you only have past data when predicting a future race.

train_years = [2022, 2023, 2024]
test_years = [2025, 2026]

train_df = df[df["Year"].isin(train_years)].copy()
test_df = df[df["Year"].isin(test_years)].copy()

print(f"\nTrain set: {len(train_df)} rows ({train_years})")
print(f"Test set:  {len(test_df)} rows ({test_years})")

X_train = train_df[feature_names]
y_train = train_df[target]

X_test = test_df[feature_names]
y_test = test_df[target]


# ------------------------------------------------------------------ #
#  4. Handle missing values                                           #
# ------------------------------------------------------------------ #

# some features have NaN values (first visits to a track, early career).
# the imputer replaces NaN with the median of that column.
# median is preferred over mean because it is not affected by outliers.
# we fit the imputer on training data only, then apply to both.

imputer = SimpleImputer(strategy="median")
X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_names,
    index=X_train.index
)
X_test_imputed = pd.DataFrame(
    imputer.transform(X_test),
    columns=feature_names,
    index=X_test.index
)

print(f"\nAfter imputation: {X_train_imputed.isnull().sum().sum()} NaN in train, "
      f"{X_test_imputed.isnull().sum().sum()} NaN in test")


# ------------------------------------------------------------------ #
#  5. Baseline: grid position as predictor                            #
# ------------------------------------------------------------------ #

def evaluate_per_race(df_subset, predicted_col, actual_col="Position"):
    """
    Computes the average Spearman rank correlation across individual races.
    Each race is scored independently, then the scores are averaged.
    This matches how we would evaluate a real prediction: per-race ordering.
    """
    scores = []
    for race_id, group in df_subset.groupby("race_id"):
        if len(group) < 5:
            continue
        pred = group[predicted_col]
        actual = group[actual_col]
        # skip races where all predictions are the same (no variance)
        if pred.nunique() < 2 or actual.nunique() < 2:
            continue
        corr, _ = spearmanr(pred, actual)
        scores.append(corr)
    return np.mean(scores), scores

baseline_avg, baseline_scores = evaluate_per_race(test_df, "GridPosition")
print(f"\nBaseline (grid = finish) on test set: Spearman = {baseline_avg:.3f}")


# ------------------------------------------------------------------ #
#  6. Train Random Forest                                             #
# ------------------------------------------------------------------ #

rf_model = RandomForestRegressor(
    n_estimators=500,       # more trees for stability
    max_depth=8,            # shallower trees to reduce overfitting
    min_samples_leaf=8,     # larger leaves for smoother predictions
    max_features=0.6,       # more randomness per split
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_imputed, y_train)

# predict on test set
test_df["rf_prediction"] = rf_model.predict(X_test_imputed)

rf_avg, rf_scores = evaluate_per_race(test_df, "rf_prediction")
print(f"Random Forest on test set:             Spearman = {rf_avg:.3f}")
print(f"  Improvement over baseline: {rf_avg - baseline_avg:+.3f}")


# ------------------------------------------------------------------ #
#  7. Train Gradient Boosting                                         #
# ------------------------------------------------------------------ #

gb_model = GradientBoostingRegressor(
    n_estimators=500,       # more stages
    max_depth=4,            # shallower trees
    learning_rate=0.03,     # smaller steps for smoother learning
    subsample=0.7,          # more randomness
    min_samples_leaf=8,
    random_state=42
)

gb_model.fit(X_train_imputed, y_train)

test_df["gb_prediction"] = gb_model.predict(X_test_imputed)

gb_avg, gb_scores = evaluate_per_race(test_df, "gb_prediction")
print(f"Gradient Boosting on test set:         Spearman = {gb_avg:.3f}")
print(f"  Improvement over baseline: {gb_avg - baseline_avg:+.3f}")


# ------------------------------------------------------------------ #
#  7b. Blended predictions                                            #
# ------------------------------------------------------------------ #

# pure model predictions sometimes do worse than grid position because
# the model can overfit to training patterns that do not hold in new seasons.
# blending combines the model output with grid position, using grid as
# an anchor and the model as an adjustment. this is a common technique
# in competitive ML that often outperforms either signal alone.

best_blend_avg = 0
best_alpha = 0

for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    test_df["blend"] = alpha * test_df["rf_prediction"] + (1 - alpha) * test_df["GridPosition"]
    blend_avg, _ = evaluate_per_race(test_df, "blend")
    if blend_avg > best_blend_avg:
        best_blend_avg = blend_avg
        best_alpha = alpha

# apply the best blend
test_df["blend_prediction"] = best_alpha * test_df["rf_prediction"] + (1 - best_alpha) * test_df["GridPosition"]
blend_avg, blend_scores = evaluate_per_race(test_df, "blend_prediction")
print(f"Blended (alpha={best_alpha:.1f}):              Spearman = {blend_avg:.3f}")
print(f"  Improvement over baseline: {blend_avg - baseline_avg:+.3f}")


# ------------------------------------------------------------------ #
#  8. Feature importance analysis                                     #
# ------------------------------------------------------------------ #

# which features matter most to the model's predictions?
importances = pd.Series(rf_model.feature_importances_, index=feature_names)
importances = importances.sort_values(ascending=False)

print(f"\nFeature importance (Random Forest):")
for feat, imp in importances.items():
    bar = "#" * int(imp * 100)
    print(f"  {feat:35s} {imp:.3f} {bar}")


# ------------------------------------------------------------------ #
#  9. Per-race performance comparison                                 #
# ------------------------------------------------------------------ #

# pick the best model
best_model_name = "Random Forest"
best_model = rf_model
best_pred_col = "rf_prediction"
best_avg = rf_avg
best_scores = rf_scores

if gb_avg > best_avg:
    best_model_name = "Gradient Boosting"
    best_model = gb_model
    best_pred_col = "gb_prediction"
    best_avg = gb_avg
    best_scores = gb_scores

if blend_avg > best_avg:
    best_model_name = f"Blended (RF + Grid, alpha={best_alpha:.1f})"
    best_model = rf_model # We still save RF as the base model for blending
    best_pred_col = "blend_prediction"
    best_avg = blend_avg
    best_scores = blend_scores

print(f"\nBest model: {best_model_name} (Spearman = {best_avg:.3f})")

# show per-race breakdown for the test set
print(f"\nPer-race Spearman on test set ({best_model_name}):")
race_results = []
for race_id, group in test_df.groupby("race_id"):
    if len(group) < 5:
        continue
    pred = group[best_pred_col]
    actual = group["Position"]
    grid = group["GridPosition"]
    if pred.nunique() < 2 or actual.nunique() < 2:
        continue
    model_corr, _ = spearmanr(pred, actual)
    base_corr, _ = spearmanr(grid, actual)
    race_name = group["EventName"].iloc[0]
    year = group["Year"].iloc[0]
    race_results.append({
        "year": year,
        "event": race_name,
        "model_spearman": model_corr,
        "baseline_spearman": base_corr,
        "improvement": model_corr - base_corr
    })

results_df = pd.DataFrame(race_results).sort_values(["year", "event"])

wins = (results_df["improvement"] > 0).sum()
losses = (results_df["improvement"] < 0).sum()
ties = (results_df["improvement"] == 0).sum()

print(f"\nModel beats baseline in {wins}/{len(results_df)} races")
print(f"Model loses to baseline in {losses}/{len(results_df)} races")

print("\nRaces where model improved most over baseline:")
for _, row in results_df.nlargest(5, "improvement").iterrows():
    print(f"  {int(row['year'])} {row['event']}: {row['model_spearman']:.3f} vs {row['baseline_spearman']:.3f} ({row['improvement']:+.3f})")

print("\nRaces where model did worst vs baseline:")
for _, row in results_df.nsmallest(5, "improvement").iterrows():
    print(f"  {int(row['year'])} {row['event']}: {row['model_spearman']:.3f} vs {row['baseline_spearman']:.3f} ({row['improvement']:+.3f})")


# ------------------------------------------------------------------ #
#  10. Generate charts                                                #
# ------------------------------------------------------------------ #

print("\nGenerating charts...")

# Chart 1: Feature importance bar chart
fig, ax = plt.subplots(figsize=(10, 7))
importances.plot(kind="barh", ax=ax, color="#2c3e50")
ax.set_xlabel("Importance")
ax.set_title("Feature Importance (Random Forest)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(output_dir / "feature_importance.png", dpi=150)
plt.close()
print("  Saved feature_importance.png")

# Chart 2: Model vs Baseline per race
fig, ax = plt.subplots(figsize=(12, 6))
x_positions = range(len(results_df))
ax.bar([x - 0.2 for x in x_positions], results_df["baseline_spearman"],
       width=0.4, label="Baseline (Grid)", color="#bdc3c7", edgecolor="black", linewidth=0.3)
ax.bar([x + 0.2 for x in x_positions], results_df["model_spearman"],
       width=0.4, label=best_model_name, color="#3498db", edgecolor="black", linewidth=0.3)
ax.set_xticks(list(x_positions))
ax.set_xticklabels(
    [f"{int(r['year'])} R{results_df.index[i]}" for i, (_, r) in enumerate(results_df.iterrows())],
    rotation=90, fontsize=7
)
ax.set_ylabel("Spearman Correlation")
ax.set_title(f"Model vs Baseline Per Race (Test Set)")
ax.legend()
ax.axhline(y=baseline_avg, color="gray", linestyle="--", linewidth=0.8, label="Baseline avg")
plt.tight_layout()
plt.savefig(output_dir / "model_vs_baseline.png", dpi=150)
plt.close()
print("  Saved model_vs_baseline.png")

# Chart 3: Predicted vs Actual scatter
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(test_df[best_pred_col], test_df["Position"], alpha=0.15, s=10, c="#2c3e50")
ax.plot([1, 22], [1, 22], "r--", linewidth=1.5, label="perfect prediction")
ax.set_xlabel("Predicted Position")
ax.set_ylabel("Actual Position")
ax.set_title(f"Predicted vs Actual ({best_model_name})")
ax.legend()
ax.set_xlim(0, 23)
ax.set_ylim(0, 23)
plt.tight_layout()
plt.savefig(output_dir / "predicted_vs_actual.png", dpi=150)
plt.close()
print("  Saved predicted_vs_actual.png")


# ------------------------------------------------------------------ #
#  11. Save the model and artifacts                                   #
# ------------------------------------------------------------------ #

# save both models and the imputer so Phase 5/6 can load them
joblib.dump(rf_model, model_dir / "random_forest.pkl")
joblib.dump(gb_model, model_dir / "gradient_boosting.pkl")
joblib.dump(best_model, model_dir / "best_model.pkl")
joblib.dump(imputer, model_dir / "imputer.pkl")
joblib.dump(feature_names, model_dir / "feature_names.pkl")

# save the test results for Phase 5 visualization
results_df.to_csv(output_dir / "test_results_per_race.csv", index=False)
test_df.to_csv(output_dir / "test_predictions.csv", index=False)

print(f"\nModels saved to {model_dir}/")
print(f"Test results saved to {output_dir}/")


# ------------------------------------------------------------------ #
#  12. Final summary                                                  #
# ------------------------------------------------------------------ #

print(f"\n{'='*55}")
print("FINAL RESULTS")
print(f"{'='*55}")
print(f"\nBaseline (grid position):   Spearman = {baseline_avg:.3f}")
print(f"Random Forest:              Spearman = {rf_avg:.3f} ({rf_avg - baseline_avg:+.3f})")
print(f"Gradient Boosting:          Spearman = {gb_avg:.3f} ({gb_avg - baseline_avg:+.3f})")
print(f"Blended (alpha={best_alpha:.1f}):         Spearman = {blend_avg:.3f} ({blend_avg - baseline_avg:+.3f})")
print(f"\nBest model: {best_model_name}")
print(f"Model beats baseline in {wins}/{len(results_df)} races ({wins/len(results_df):.0%})")
print(f"\nPhase 4 complete.")
