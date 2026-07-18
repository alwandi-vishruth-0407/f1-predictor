import fastf1
import datetime

year = 2026
schedule = fastf1.get_event_schedule(year)

# Find the next race or the current race
now = datetime.datetime.now()
print(f"Current Date: {now}")

for _, event in schedule.iterrows():
    if event['EventFormat'] == 'testing':
        continue
    print(f"Round {event['RoundNumber']}: {event['EventName']} - Race Date: {event['EventDate']}")
