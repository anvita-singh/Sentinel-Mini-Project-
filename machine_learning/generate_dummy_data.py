import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

def generate_sample(timestamp, mode="normal"):
    """Generates one sensor packet matching the exact SENTINEL ESP32 JSON contract."""
    if mode == "normal":
        surface_temp = np.random.normal(34.0, 0.8)          # ~34°C normal running temp
        current = np.random.normal(0.45, 0.04)              # ~0.45A normal load
        rpm = np.random.normal(980.0, 12.0)                 # ~980 RPM (rated 1000 RPM)
        vib_x = np.random.normal(0.05, 0.02)
        vib_y = np.random.normal(0.04, 0.02)
        vib_z = np.random.normal(1.00, 0.03)                # ~1g gravity + minor vibration
        base_grid = np.random.normal(32.0, 0.7, (8, 8))
        base_grid[3:5, 3:5] += np.random.uniform(1.5, 2.5)  # Mild central motor warmth
        label = 1  # 1 = Normal

    elif mode == "overheating":
        surface_temp = np.random.normal(48.0, 1.5)
        current = np.random.normal(0.65, 0.06)
        rpm = np.random.normal(940.0, 20.0)
        vib_x = np.random.normal(0.08, 0.03)
        vib_y = np.random.normal(0.07, 0.03)
        vib_z = np.random.normal(1.02, 0.04)
        base_grid = np.random.normal(38.0, 1.0, (8, 8))
        base_grid[2:6, 2:6] += np.random.uniform(8.0, 12.0) # Severe hotspot
        label = -1 # -1 = Anomaly

    elif mode == "vibration_fault":
        surface_temp = np.random.normal(36.0, 1.0)
        current = np.random.normal(0.55, 0.08)
        rpm = np.random.normal(890.0, 45.0)                 # Erratic RPM
        vib_x = np.random.normal(0.45, 0.15)                # High lateral vibration
        vib_y = np.random.normal(0.42, 0.15)
        vib_z = np.random.normal(1.25, 0.18)
        base_grid = np.random.normal(34.0, 0.9, (8, 8))
        label = -1

    elif mode == "overload":
        surface_temp = np.random.normal(41.0, 1.2)
        current = np.random.normal(1.45, 0.15)              # High current draw
        rpm = np.random.normal(680.0, 35.0)                 # Sharp RPM drop under load
        vib_x = np.random.normal(0.18, 0.05)
        vib_y = np.random.normal(0.16, 0.05)
        vib_z = np.random.normal(1.08, 0.06)
        base_grid = np.random.normal(36.0, 0.8, (8, 8))
        base_grid[3:5, 3:5] += np.random.uniform(4.0, 6.0)
        label = -1

    return {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "surface_temperature": round(float(surface_temp), 2),
        "current": round(float(current), 3),
        "rpm": round(float(rpm), 1),
        "vibration_x": round(float(vib_x), 3),
        "vibration_y": round(float(vib_y), 3),
        "vibration_z": round(float(vib_z), 3),
        "thermal_grid": json.dumps(np.round(base_grid, 2).tolist()),
        "ground_truth": label
    }

if __name__ == "__main__":
    start_time = datetime(2026, 12, 4, 10, 0, 0)
    records = []

    # 800 Normal samples (for training + normal validation)
    for i in range(800):
        records.append(generate_sample(start_time + timedelta(seconds=i), "normal"))

    # 150 Controlled anomaly samples (50 of each fault type, for testing only)
    for i in range(50):
        records.append(generate_sample(start_time + timedelta(seconds=800 + i), "overheating"))
    for i in range(50):
        records.append(generate_sample(start_time + timedelta(seconds=850 + i), "vibration_fault"))
    for i in range(50):
        records.append(generate_sample(start_time + timedelta(seconds=900 + i), "overload"))

    df = pd.DataFrame(records)
    df.to_csv("data/synthetic_motor_data.csv", index=False)
    print(f"Saved {len(df)} samples to data/synthetic_motor_data.csv")