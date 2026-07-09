import fastf1
fastf1.Cache.enable_cache('data/cache')
session = fastf1.get_session(2025, 'Great Britain', 'R')
session.load(telemetry=False)

#results
print('='*60)
print('what you get about each drivers race')
print('='*60)
print(f"shape: {session.results.shape}")
print(f"columns : {session.results.columns.tolist()}")
print()
cols=['Abbreviation', 'TeamName', 'GridPosition', 'Position', 'Status', 'Points']
print(session.results[cols].to_string())

#laps
print("\n" + "=" * 60)
print("LAPS: Every lap by every driver")
print("=" * 60)
print(f"Shape: {session.laps.shape}")
print(f"Total laps recorded: {len(session.laps)}")
print(f"Drivers: {session.laps['Driver'].nunique()}")
print()

#showing charles laps
lec_laps= session.laps.pick_driver('LEC').head()
print("leclercs first 5 laps")
print(lec_laps[['LapNumber', 'LapTime', 'Sector1Time', 'Sector2Time', 
                'Sector3Time', 'Compound', 'TyreLife']].to_string())
#weather 

print("\n" + "=" * 60)
print("WEATHER: Conditions during the race")
print("=" * 60)
print(f"Shape: {session.weather_data.shape}")
print(session.weather_data.head(10).to_string())
