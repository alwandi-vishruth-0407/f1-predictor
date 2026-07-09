# 🏎️ F1 Predictor — Learning Roadmap & Project Guide

> This guide explains how the project works, how to pull data, what you need to learn, and what tasks you can do in parallel while learning.

---

## 📋 Table of Contents

1. [Project Architecture Overview](#1-project-architecture-overview)
2. [Git Status & Fixes Needed](#2-git-status--fixes-needed)
3. [Core Concepts You Need to Learn](#3-core-concepts-you-need-to-learn)
4. [How Data Pulling Works (FastF1)](#4-how-data-pulling-works-fastf1)
5. [What Data You Can Access](#5-what-data-you-can-access)
6. [Parallel Tasks You Can Start Now](#6-parallel-tasks-you-can-start-now)
7. [Step-by-Step Learning Path](#7-step-by-step-learning-path)
8. [Common Pitfalls](#8-common-pitfalls)

---

## 1. Project Architecture Overview

```
f1-predictor/
├── data/
│   ├── raw/           # Original data downloaded from FastF1 (manual or scripted)
│   ├── processed/     # Cleaned, merged, feature-engineered datasets (your output)
│   └── cache/         # FastF1 HTTP cache (auto-generated, should NOT be in git)
├── notebooks/         # Jupyter notebooks for exploration & prototyping
├── src/               # Python source code (modules you'll write)
├── venv/              # Python virtual environment (NOT in git ✓)
├── requirements.txt   # All Python dependencies
├── test1.py           # Quick test: fetches 2024 Bahrain GP data
└── .gitignore         # Git ignore rules (currently empty — needs fixing)
```

### How It All Fits Together

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   FastF1 API    │────▶│   data/raw/     │────▶│  data/processed/│
│  (Ergast/F1 API)│     │  (raw sessions) │     │(features for ML)│
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │   ML Model      │
                                               │ (scikit-learn)  │
                                               └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │  Predictions    │
                                               │ (race outcomes) │
                                               └─────────────────┘
```

**Your prediction pipeline will eventually look like this:**
1. **Fetch** → Pull historical F1 data using `fastf1`
2. **Clean** → Handle missing values, normalize data, merge sources
3. **Engineer Features** → Create predictive features (e.g., qualifying position, track history, weather, tire strategy)
4. **Train Model** → Use scikit-learn to train on historical data
5. **Predict** → Predict finishing positions, podium chances, or race winners

---

## 2. Git Status & Fixes Needed

### ✅ Good
- `venv/` is NOT tracked in Git (0 files)
- Only 14 files are tracked

### ⚠️ Problem
- `data/cache/` files ARE in Git (12 files, ~24 MB)
- `.gitignore` is empty — nothing is being ignored
- Cache files are auto-generated and should not be version-controlled

### 🔧 Fix This Now

Run these commands in your terminal inside the project folder:

```bash
# 1. Remove cached files from git (but keep them locally)
git rm -r --cached data/cache/

# 2. Create a proper .gitignore
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
.venv/

# Jupyter
.ipynb_checkpoints/

# Data & Cache
data/cache/
data/raw/*.csv
data/processed/*.csv
!data/raw/.gitkeep
!data/processed/.gitkeep

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
EOF

# 3. Add placeholder files so empty folders are tracked
touch data/raw/.gitkeep
touch data/processed/.gitkeep

# 4. Stage and commit the fix
git add .gitignore data/raw/.gitkeep data/processed/.gitkeep
git commit -m "fix: remove cache from git, add proper .gitignore"
```

---

## 3. Core Concepts You Need to Learn

### A. FastF1 Library (Your Data Source)

**FastF1** is a Python package that wraps the official F1 timing data API and the Ergast database. It gives you access to:

| Data Type | What It Is | Use for Prediction? |
|-----------|-----------|---------------------|
| **Lap times** | Each driver's lap time per lap | ⭐⭐⭐ Critical |
| **Telemetry** | Speed, throttle, brake, gear, RPM per timestamp | ⭐⭐ Advanced |
| **Position data** | Car position on track (x, y coordinates) | ⭐⭐ Advanced |
| **Weather data** | Track temp, air temp, humidity, rain | ⭐⭐⭐ Critical |
| **Race control messages** | Flags, penalties, incidents | ⭐⭐ Important |
| **Session results** | Grid position, finish position, points | ⭐⭐⭐ Critical |
| **Driver info** | Team, driver number, nationality | ⭐ Supporting |
| **Track status** | Green/yellow/red flag periods | ⭐⭐ Important |

### B. Key FastF1 Concepts

```python
import fastf1

# Enable caching (saves API responses so you don't re-download)
fastf1.Cache.enable_cache('data/cache')

# Get a session: year, event, session_type
# Session types: 'FP1', 'FP2', 'FP3', 'Q', 'R' (Qualifying, Race)
session = fastf1.get_session(2024, 'Bahrain', 'R')  # 2024 Bahrain Race

# Load the data (this hits the API or cache)
session.load()

# Access results
print(session.results)

# Access lap times
laps = session.laps
print(laps.head())

# Access telemetry for a specific driver
ver_laps = laps.pick_driver('VER')  # Max Verstappen
fastest_lap = ver_laps.pick_fastest()
telemetry = fastest_lap.get_telemetry()
```

### C. Ergast Database (Historical Data)

FastF1 includes access to the **Ergast Motor Racing Database**, which has historical F1 data going back to 1950. This is key for training your model on many seasons.

```python
from fastf1.ergast import Ergast

ergast = Ergast()

# Get all races in a season
races = ergast.get_race_schedule(2023)

# Get driver standings
standings = ergast.get_driver_standings(2023)

# Get constructor standings
constructors = ergast.get_constructor_standings(2023)

# Get results for a specific race
results = ergast.get_race_results(2023, 1)  # Round 1
```

### D. What You Need to Learn (Prioritized)

| Priority | Topic | Why It Matters | Resource |
|----------|-------|---------------|----------|
| **1** | Pandas DataFrames | All F1 data comes as DataFrames | [pandas.pydata.org/docs](https://pandas.pydata.org/docs/) |
| **2** | FastF1 basics | This is your ONLY data source | [docs.fastf1.dev](https://docs.fastf1.dev/) |
| **3** | Data merging/joining | Combine lap times + weather + results | pandas `merge()` docs |
| **4** | Feature engineering | Raw data → predictive features | Any ML course |
| **5** | scikit-learn basics | Train regression/classification models | [scikit-learn.org](https://scikit-learn.org/) |
| **6** | Jupyter notebooks | Explore data interactively | Built-in, just practice |

---

## 4. How Data Pulling Works (FastF1)

### The Data Flow

```
Your Script (test1.py)
        │
        ▼
┌───────────────┐
│  fastf1.get_  │  ← Identifies which race/session you want
│   session()   │
└───────────────┘
        │
        ▼
┌───────────────┐
│ session.load()│  ← Downloads from F1 API or reads from cache
└───────────────┘
        │
        ▼
┌───────────────┐
│  data/cache/  │  ← SQLite cache + .ff1pkl files stored here
│  (local disk) │
└───────────────┘
        │
        ▼
┌───────────────┐
│ Pandas DataFrames│ ← You interact with this
└───────────────┘
```

### What Happens When You Run `test1.py`

```python
import fastf1

# 1. Tells FastF1 where to store cached API responses
fastf1.Cache.enable_cache('data/cache')

# 2. Requests the 2024 Bahrain Grand Prix, Race session
session = fastf1.get_session(2024, 'Bahrain', 'R')

# 3. Loads ALL available data for that session:
#    - Session info (event name, date, circuit)
#    - Results (finishing positions, points, status)
#    - Lap times (every lap by every driver)
#    - Telemetry (speed, throttle, brake per driver)
#    - Weather (track/air temp, humidity, rainfall)
#    - Position data (car location on track)
#    - Race control messages (flags, penalties)
session.load()

# 4. Prints the first 5 rows of the results DataFrame
print(session.results.head())
```

### Output of `test1.py`

When you run it, you should see something like:

```
   DriverNumber  Position            Driver            Team  ...  Time Status
0             1         1  Max Verstappen  Red Bull Racing  ...  ...   Finished
1            11         2    Sergio Perez  Red Bull Racing  ...  ...   Finished
2            55         3    Carlos Sainz           Ferrari  ...  ...   Finished
...
```

### Important Notes About Data Availability

| Data Type | Availability | Latency |
|-----------|-------------|---------|
| Race results | Immediate after session | ~minutes |
| Lap times | Immediate after session | ~minutes |
| Weather | Immediate after session | ~minutes |
| Telemetry | After session | ~30 min |
| Position data | After session | ~30 min |
| Live timing | During session | Real-time |

**Current season data** is available immediately. **Historical data** (pre-2018) may have limited telemetry but full results/lap times via Ergast.

---

## 5. What Data You Can Access

### Session-Level Data

```python
session = fastf1.get_session(2024, 'Bahrain', 'R')
session.load()

# Results (grid position, finish position, status, points)
session.results

# All laps (lap number, lap time, sector times, compound, tyre life)
session.laps

# Weather data (track temp, air temp, humidity, pressure, wind, rain)
session.weather_data

# Race control messages (flags, penalties, incidents)
session.race_control_messages
```

### Lap-Level Data

```python
laps = session.laps

# Key columns in laps DataFrame:
# - Time: Session time when lap started
# - Driver: Driver abbreviation (VER, HAM, LEC, etc.)
# - LapTime: Lap time as timedelta
# - LapNumber: Lap number
# - Stint: Stint number
# - PitOutTime: Time when car left pits
# - PitInTime: Time when car entered pits
# - Sector1Time, Sector2Time, Sector3Time
# - SpeedI1, SpeedI2, SpeedFL (intermediate & finish line speeds)
# - Compound: Tyre compound (SOFT, MEDIUM, HARD, INTER, WET)
# - TyreLife: Laps on current tyre set
# - Team: Team name
# - TrackStatus: Track status code (1=green, 2=yellow, 4=SC, 5=red, etc.)
```

### Telemetry Data (High Frequency)

```python
# Get telemetry for a specific lap
fastest = session.laps.pick_driver('VER').pick_fastest()
tel = fastest.get_telemetry()

# Key columns in telemetry:
# - Time: Session time
# - Speed: Car speed (km/h)
# - Throttle: Throttle position (%)
# - Brake: Brake status (boolean)
# - Gear: Gear number
# - RPM: Engine RPM
# - DRS: DRS status (0-14, where >10 = open)
# - X, Y, Z: Car position on track
```

---

## 6. Parallel Tasks You Can Start Now

While you're learning, here are concrete tasks you can work on **right now** that don't require deep ML knowledge:

### ✅ Task 1: Fix Git (5 minutes)
Follow the commands in [Section 2](#2-git-status--fixes-needed) above.

### ✅ Task 2: Explore What Data Looks Like (15 minutes)

Create a notebook called `notebooks/01_data_exploration.ipynb` and run this:

```python
import fastf1
import pandas as pd

fastf1.Cache.enable_cache('../data/cache')

# Load a race
session = fastf1.get_session(2024, 'Bahrain', 'R')
session.load()

# Explore results
print("=== RESULTS ===")
print(session.results.columns.tolist())
print(session.results.head())

# Explore laps
print("\n=== LAPS ===")
print(session.laps.columns.tolist())
print(session.laps.head())

# Explore weather
print("\n=== WEATHER ===")
print(session.weather_data.head())

# How many laps per driver?
print("\n=== LAPS PER DRIVER ===")
print(session.laps['Driver'].value_counts())
```

### ✅ Task 3: Pull Data for Multiple Races (30 minutes)

Create `src/data_fetcher.py`:

```python
"""Fetch and save F1 race data using FastF1."""
import fastf1
import pandas as pd
from pathlib import Path

fastf1.Cache.enable_cache('data/cache')

def fetch_race_results(year: int, save_dir: str = 'data/raw'):
    """Fetch all race results for a season and save as CSV."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Get race schedule
    schedule = fastf1.get_event_schedule(year)
    
    all_results = []
    for _, event in schedule.iterrows():
        if event['EventFormat'] == 'testing':
            continue  # Skip testing sessions
        
        try:
            session = fastf1.get_session(year, event['RoundNumber'], 'R')
            session.load()
            results = session.results.copy()
            results['Year'] = year
            results['RoundNumber'] = event['RoundNumber']
            results['EventName'] = event['EventName']
            all_results.append(results)
            print(f"✓ Loaded {year} {event['EventName']}")
        except Exception as e:
            print(f"✗ Failed {event['EventName']}: {e}")
    
    if all_results:
        df = pd.concat(all_results, ignore_index=True)
        df.to_csv(save_path / f'results_{year}.csv', index=False)
        print(f"\nSaved {len(df)} records to {save_path}/results_{year}.csv")
        return df
    return None

if __name__ == '__main__':
    # Fetch 2023 data (2024 might still be incomplete)
    fetch_race_results(2023)
```

Run it:
```bash
python src/data_fetcher.py
```

### ✅ Task 4: Understand What Makes a Good F1 Predictor (20 minutes)

Research and list out what features might predict race outcomes:

| Feature | Data Source | How to Get It |
|---------|-------------|---------------|
| Qualifying position | Session results | `session.results['GridPosition']` |
| Starting position | Session results | `session.results['GridPosition']` |
| Driver championship standing | Ergast API | `Ergast().get_driver_standings(year)` |
| Constructor standing | Ergast API | `Ergast().get_constructor_standings(year)` |
| Track history (avg finish at this track) | Historical results | Calculate from past races |
| Recent form (last 3 races avg finish) | Historical results | Rolling average |
| Weather conditions | Session weather | `session.weather_data` |
| Tyre strategy | Lap data | `session.laps['Compound']`, pit stops |
| Track temperature | Weather data | `session.weather_data['TrackTemp']` |
| Overtaking difficulty | Track characteristics | Research/track knowledge |

### ✅ Task 5: Create a Simple Baseline Prediction (1 hour)

Before any ML, create a simple rule-based predictor:

**"The pole position predictor"**: Predict that the driver who starts in P1 wins the race.

Calculate its accuracy:
```python
import pandas as pd

# Load your saved data
df = pd.read_csv('data/raw/results_2023.csv')

# Simple prediction: GridPosition == 1 wins
df['Predicted_Winner'] = (df['GridPosition'] == 1).astype(int)
df['Actual_Winner'] = (df['Position'] == 1).astype(int)

# Accuracy
accuracy = (df['Predicted_Winner'] == df['Actual_Winner']).mean()
print(f"Pole-to-win accuracy: {accuracy:.2%}")

# How about podium prediction? (Top 3)
df['Predicted_Podium'] = (df['GridPosition'] <= 3).astype(int)
df['Actual_Podium'] = (df['Position'] <= 3).astype(int)
podium_accuracy = (df['Predicted_Podium'] == df['Actual_Podium']).mean()
print(f"Top-3 grid to podium accuracy: {podium_accuracy:.2%}")
```

This gives you a **baseline** to beat with ML.

---

## 7. Step-by-Step Learning Path

### Week 1: Data Familiarization
- [ ] Run `test1.py` and understand every line
- [ ] Complete Task 2 (exploration notebook)
- [ ] Complete Task 3 (fetch multiple races)
- [ ] Read FastF1 documentation: [docs.fastf1.dev](https://docs.fastf1.dev/)
- [ ] Learn pandas basics: indexing, filtering, groupby, merge

### Week 2: Feature Engineering
- [ ] Complete Task 4 (list all possible features)
- [ ] Write code to calculate driver/constructor standings over time
- [ ] Calculate rolling averages (recent form)
- [ ] Build a "features DataFrame" that combines all sources

### Week 3: Baseline & First Model
- [ ] Complete Task 5 (baseline predictor)
- [ ] Train a simple model (e.g., Random Forest or XGBoost)
- [ ] Predict: finishing position, points scored, or top-3 finish
- [ ] Evaluate with train/test split (e.g., train on 2022-2023, test on 2024)

### Week 4: Iteration
- [ ] Add more features
- [ ] Try different models
- [ ] Build a prediction script for upcoming races

---

## 8. Common Pitfalls

| Pitfall | Why It Happens | Solution |
|---------|---------------|----------|
| Cache files in Git | `.gitignore` was empty | Follow Task 1 fix |
| Data takes forever to load | No cache enabled | Always call `Cache.enable_cache()` |
| Missing data for old races | Pre-2018 has limited telemetry | Use Ergast for historical, FastF1 for recent |
| Predicting on training data | Data leakage | Always split by time (train on past, test on future) |
| Forgetting that F1 has team orders | Two cars same team don't compete equally | Include team dynamics in features |
| Weather changes everything | Rain/safety cars shuffle grid | Include weather as a feature, or predict separately |

---

## Quick Reference: FastF1 Session Types

| Code | Session |
|------|---------|
| `FP1` | Free Practice 1 |
| `FP2` | Free Practice 2 |
| `FP3` | Free Practice 3 |
| `Q` | Qualifying |
| `SQ` | Sprint Qualifying |
| `S` | Sprint Race |
| `R` | Race |

## Quick Reference: Useful FastF1 Functions

```python
# Get event schedule for a year
schedule = fastf1.get_event_schedule(2024)

# Get specific event
event = fastf1.get_event(2024, 'Bahrain')

# Get session from event
session = event.get_session('R')

# Pick specific driver's data
driver_laps = session.laps.pick_driver('HAM')

# Pick specific team's data
team_laps = session.laps.pick_team('Red Bull Racing')

# Get fastest lap only
fastest = session.laps.pick_fastest()

# Get all drivers in session
drivers = session.results['Abbreviation'].tolist()
```

---

*Generated for your F1 Predictor project. Update this doc as you learn and build.*
