import pandas as pd

files = [
    'race_results_2022', 'race_results_2023', 'race_results_2024',
    'qualifying_results_2022', 'qualifying_results_2023', 'qualifying_results_2024'
]

for f in files:
    df = pd.read_csv(f'data/raw/{f}.csv')
    print(f'{f}: {df.shape[0]} rows, {df.shape[1]} cols')

# Quick sample of 2024 race results
print('\n--- Sample: race_results_2024 ---')
df = pd.read_csv('data/raw/race_results_2024.csv')
print(df[['Abbreviation','TeamName','GridPosition','Position','EventName']].head(10).to_string())
