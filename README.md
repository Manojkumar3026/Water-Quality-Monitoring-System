
# Water Quality Monitoring System (Simulated)

This package provides a self-contained, simulated Water Quality Monitoring System with:
- A Tkinter GUI (`gui_main.py`) that visualizes collected sensor data and predicted values.
- A backend module (`final5m.py`) that simulates sensor data, trains a Random Forest model, and provides recommendations.

## Features
- Simulation mode (no hardware required). Use the default `SIM` input to run.
- Real-time plotting using Matplotlib embedded inside Tkinter.
- Simple model training and prediction. For small datasets the system uses an identity fallback.
- Recommendations based on pH, turbidity, and TDS thresholds.

## Requirements
Recommended Python environment (tested with Python 3.8+):
```
pip install numpy matplotlib scikit-learn joblib
```
Optional (for real hardware or ThingSpeak usage):
```
pip install pyserial requests
```

## How to run
1. Unzip the project folder.
2. Install requirements (see above).
3. Run:
```
python gui_main.py
```
4. In the GUI choose `Serial (SIM)` or `ThingSpeak (SIM)` and ensure the input field is `SIM` (default) to run in simulation mode.
5. Click **Start Monitoring**. Click **Stop Monitoring** to stop.

## Files
- `gui_main.py` : Main GUI application.
- `final5m.py` : Data simulation, training, prediction, and recommendation utilities.
- `requirements.txt` : Minimal package list.

## Notes
- This distributed package uses simulation by default. If you want to connect real sensors or ThingSpeak, edit `final5m.py` with appropriate implementations for serial/HTTP access and install required packages.
- The GUI requires a display (won't run headlessly on servers without X/Wayland unless you use a virtual display).
