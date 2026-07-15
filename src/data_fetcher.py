#data-fetcher : downloads F1 race and qualifying results for multiple seasons 
import fastf1
import pandas as pd
from pathlib import Path 

#setup 
fastf1.Cache.enable_cache('data/cache') #cache = stores the files so we dont have to redownload them which seasons and sessions we want
save_dir = Path('data/raw')
save_dir.mkdir(parents=True ,exist_ok =True) #creates folder if doesnt exist 

def fetch_season_results(year: int) -> pd.DataFrame :
    #fetch race results for every race in a given season ; 
    #args - takes in f1 year 
    #result -returns a dataframe with all driver-race results for the season or none if no data can be fetched 
    all_results = [] 
    schedule = fastf1.get_event_schedule(year) # get event schedule for the year 

    for _, event in schedule.iterrows():
        if event['EventFormat'] == 'testing': continue 
        round_num = event['RoundNumber']
        event_name= event['EventName']

        try:#get the session results and load it 
            session = fastf1.get_session(year,round_num,'R')
            session.load(telemetry=False, weather=False, messages=False)
            # get the session results and copy it and add contexts columns 
            results = session.results.copy()

            results['Year'] = year 
            results['EventName'] = event_name 
            results['RoundNumber'] = round_num

            all_results.append(results)
            print(f" Round {round_num} {event_name}")
        except Exception as e:
            print(f"Could not fetch round {round_num} {event_name}: {e}")

    if all_results:
        return pd.concat(all_results,ignore_index = True)
    return None 

def fetch_season_qualifying(year: int)-> pd.DataFrame: 
    # fetch the qualifying results for every race in a given season , same structure as fetch_season_results but uses session type 'Q'
    all_results = []
    schedule = fastf1.get_event_schedule(year)

    for _, event in schedule.iterrows():
        if event['EventFormat'] == 'testing': 
            continue 

        round_num = event['RoundNumber']
        event_name = event['EventName']

        try:
            session = fastf1.get_session(year,round_num,'Q')
            session.load(telemetry=False, weather=False, messages=False)

            results = session.results.copy()
            results['Year'] = year
            results['RoundNumber'] = round_num
            results['EventName'] = event_name

            all_results.append(results)
            print(f"   Round {round_num}: {event_name} (Qualifying)")
        except Exception as e:
            print(f"  X Round {round_num}: {event_name} (Qualifying) - {e}")
    
    if all_results:
        return pd.concat(all_results, ignore_index=True)
    return None

if __name__ == '__main__':
    # ── RATE LIMIT: 500 API calls/hour ──
    # Each season uses ~250 calls (22 races x 2 sessions x ~6 calls each)
    # So we can only fetch ONE season per run safely.
    #
    # Run 1: Set to [2025], run the script, wait 1 hour
    # Run 2: Change to [2026], run the script
    #
    # Already fetched: 2022, 2023, 2024

    seasons = [2026]  # Change to [2026] after this run completes

    for year in seasons:
        print(f"\n{'='*50}")
        print(f"  Fetching {year} Season")
        print(f"{'='*50}")

        # Fetch race results
        print(f"\n Race Results:")
        race_df = fetch_season_results(year)
        if race_df is not None:
            race_df.to_csv(save_dir / f'race_results_{year}.csv', index=False)
            print(f"  Saved {len(race_df)} rows")
        
        # Fetch qualifying results
        print(f"\n  Qualifying Results:")
        qual_df = fetch_season_qualifying(year)
        if qual_df is not None:
            qual_df.to_csv(save_dir / f'qualifying_results_{year}.csv', index=False)
            print(f"  Saved {len(qual_df)} rows")

    print(f"\n{'='*50}")
    print("Done! Check data/raw/ for CSV files.")
    print("If you need another season, change the seasons list and re-run after 1 hour.")
    print(f"{'='*50}")