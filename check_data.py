import pandas as pd
import os

files = [
    'race_results_2022', 'race_results_2023', 'race_results_2024',
    'race_results_2025', 'race_results_2026',
    'qualifying_results_2022', 'qualifying_results_2023', 'qualifying_results_2024',
    'qualifying_results_2025', 'qualifying_results_2026'
]

print("=== DATA STATUS ===\n")
for f in files:
    path = f'data/raw/{f}.csv'
    if os.path.exists(path):
        df = pd.read_csv(path)
        races = df['EventName'].nunique() if 'EventName' in df.columns else '?'
        print(f"  {f}: {df.shape[0]} rows, {races} races")
    else:
        print(f"  {f}: NOT FETCHED YET")

# Show sample of latest available race data
print("\n--- Sample of latest race data ---")
for year in [2026, 2025, 2024]:
    path = f'data/raw/race_results_{year}.csv'
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"\n{year} season ({df['EventName'].nunique()} races):")
        print(df[['Abbreviation','TeamName','GridPosition','Position','EventName']].head(10).to_string())
        break
