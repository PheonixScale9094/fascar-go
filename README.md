# FASCAR-GO!

This is a finish line program I made for a friend's slot car series. It watches for cars to cross the finish line and tracks what lap they are currently on.

## Installation

Virtual Environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```
Or Global:
```bash
git clone <repo-url>
cd race_tracker
pip install -r requirements.txt
```

## Usage
```bash
python3 -m fascar-go
```
Click the video window to set finish line points and side.
Press r to reset background and laps.
Press q to quit.

To remove the finish line, delete finishline.json and restart the program.