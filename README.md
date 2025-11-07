# Deadline

Homework planner built with Python + Kivy plus a lightweight ML workload predictor (pandas + scikit-learn). Desktop runs in a phone-sized window; mobile targets Android/iOS.

## Features
- Add assignments with course, type, date assigned, difficulty, due date/time, optional actual time spent
- Phone-sized window on desktop (360x640)
- Daily in-app reminder notification (while app is open) at 08:00
- Highlights overdue items, shows time remaining, and workday warnings when predicted load is high
- JSON storage in `tasks.json`; workload prediction uses DecisionTreeRegressor over pandas features

## Run (Desktop)
1. Create venv (recommended) and install deps:

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

2. Start the app:

```bash
python main.py
```

## Notes on Notifications
- Notifications use `plyer`. A daily summary fires at local 08:00 while the app is running.
- Background notifications when the app is closed require platform-specific packaging (Android/iOS services or schedulers) and are not included in this minimal version.

## Build for Android (overview)
- Use `buildozer` on Linux (WSL works): packages Kivy + Plyer.
- Quick start: install buildozer, initialize, and build an APK. See Kivy docs: `https://kivy.org/doc/stable/guide/packaging-android.html`.

## Build for iOS (overview)
- Use `kivy-ios` on macOS with Xcode. See docs: `https://kivy.org/doc/stable/guide/packaging-ios.html`.

## Date Format
- Use `YYYY-MM-DD` or `YYYY-MM-DD HH:MM` (24h). If time omitted, it defaults to `23:59`.

## App Name
- The app name is "Deadline".


