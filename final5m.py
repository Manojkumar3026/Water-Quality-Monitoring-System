
import time
import random
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
import os

MODEL_PATH = 'water_quality_model.pkl'

# ============================
# 🚀 Simulated Serial Read
# ============================
def read_serial_sim(port='SIM', simulate=True):
    """
    Simulated serial read. If simulate==True or port=='SIM' returns
    a random but realistic (pH, turbidity, tds) triplet.
    If a real serial port is provided and pyserial is installed, user
    can modify to open a real port.
    """
    if simulate or port == 'SIM':
        # pH: 5.5 - 9.0, turbidity: 0-100 NTU, tds: 0-1200 ppm
        ph = round(random.uniform(6.0, 8.0), 2)
        turb = round(random.uniform(0.5, 10.0), 2)
        tds = round(random.uniform(50, 800), 1)
        return [ph, turb, tds]
    else:
        # placeholder for real serial implementation
        raise NotImplementedError("Real serial reading not implemented in this distributed package.")

# ============================
# 🌍 Simulated ThingSpeak Fetch
# ============================
def fetch_thingspeak(api_key, channel_id=None, simulate=True):
    """
    Simulated fetch from ThingSpeak. If simulate True, returns random data.
    Otherwise, user can implement requests to ThingSpeak here.
    """
    return read_serial_sim(simulate=simulate)

# ============================
# 🏗️ Initialize Model
# ============================
def init_model():
    return RandomForestRegressor(random_state=42)

# ============================
# 📊 Train Model (Robust)
# ============================
def train_model(X, y):
    """
    Trains a RandomForestRegressor. Saves model to disk.
    If insufficient data is provided, returns a simple passthrough model.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    # If not enough rows, create a dummy model that predicts identity (next = current)
    if len(X) < 5:
        print("Not enough data to train; returning identity predictor.")
        model = None
        # Save a simple marker to disk
        try:
            joblib.dump({'type': 'identity'}, MODEL_PATH)
        except Exception:
            pass
        return None

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10, None]}
        base = init_model()
        grid = GridSearchCV(base, param_grid, cv=3, n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        joblib.dump(best_model, MODEL_PATH)
        return best_model
    except Exception as e:
        print("Training failed:", e)
        return None

# ============================
# 🔍 Get Recommendations
# ============================
def get_recommendation(ph, turbidity, tds):
    recommendations = []
    try:
        ph = float(ph); turbidity = float(turbidity); tds = float(tds)
    except Exception:
        return "Invalid sensor values."

    if ph < 6.5:
        recommendations.append("Water is acidic: consider neutralizing with lime or sodium bicarbonate.")
    elif ph > 8.5:
        recommendations.append("Water is alkaline: consider using citric acid or alum.")

    if turbidity > 5:
        recommendations.append("High turbidity: use filtration and coagulation.")

    if tds > 500:
        recommendations.append("High TDS: consider reverse osmosis or blending with low-TDS water.")

    return " | ".join(recommendations) if recommendations else "Water quality is good. No action needed."

# ============================
# 🚀 Predict Data for Next N Steps
# ============================
def predict_action(model, data, steps=30):
    """
    If a trained model is available, use it to predict 'steps' future points.
    If model is None or not trained, return repeated current data (identity prediction).
    """
    try:
        arr = []
        if model is None:
            # identity fallback
            for _ in range(steps):
                arr.append(tuple(data))
            return arr

        # model expects 2D array input
        current = np.array(data).reshape(1, -1)
        for _ in range(steps):
            pred = model.predict(current)[0]
            arr.append(tuple(pred))
            # use predicted as next input
            current = np.array(pred).reshape(1, -1)
        return arr
    except Exception as e:
        print("Prediction error:", e)
        # fallback
        return [tuple(data) for _ in range(steps)])
