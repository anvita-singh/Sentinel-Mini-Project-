import os
import csv
import json
import random
from datetime import datetime, timedelta
import numpy as np

RAW_CSV_COLUMNS = [
    "timestamp",
    "surface_temperature",
    "current",
    "rpm",
    "vibration_x",
    "vibration_y",
    "vibration_z",
    "thermal_grid",
]

FULL_CSV_COLUMNS = RAW_CSV_COLUMNS + ["fault_type", "label"]

def make_thermal_grid(ambient: float, hotspot_boost: float, hot_row: int = 3, hot_col: int = 4, noise: float = 0.25) -> list:
    grid = []
    for r in range(8):
        row = []
        for c in range(8):
            dist = np.sqrt((r - hot_row) ** 2 + (c - hot_col) ** 2)
            val = ambient + max(0.0, (4.2 - dist) * (hotspot_boost / 4.2)) + random.uniform(-noise, noise)
            row.append(round(float(val), 2))
        grid.append(row)
    return grid

def generate_sample(mode: str, ts: str) -> dict:
    if mode == "NORMAL":
        ambient = random.uniform(30.3, 31.3)
        grid = make_thermal_grid(ambient=ambient, hotspot_boost=random.uniform(3.2, 4.1))
        max_g = max(max(r) for r in grid)
        return {
            "timestamp": ts,
            "surface_temperature": round(max_g - random.uniform(0.2, 0.6), 2),
            "current": round(random.uniform(0.41, 0.48), 3),
            "rpm": round(random.uniform(985.0, 1012.0), 1),
            "vibration_x": round(random.uniform(0.03, 0.07), 3),
            "vibration_y": round(random.uniform(0.03, 0.07), 3),
            "vibration_z": round(random.uniform(0.97, 1.02), 3),
            "thermal_grid": json.dumps(grid),
            "fault_type": "NORMAL",
            "label": 1,
        }

    if mode == "THERMAL_OVERHEAT":
        ambient = random.uniform(35.0, 39.5)
        grid = make_thermal_grid(ambient=ambient, hotspot_boost=random.uniform(11.0, 16.5), hot_row=3, hot_col=3)
        max_g = max(max(r) for r in grid)
        return {
            "timestamp": ts,
            "surface_temperature": round(max_g - random.uniform(0.5, 1.5), 2),
            "current": round(random.uniform(0.58, 0.75), 3),
            "rpm": round(random.uniform(910.0, 965.0), 1),
            "vibration_x": round(random.uniform(0.06, 0.14), 3),
            "vibration_y": round(random.uniform(0.06, 0.14), 3),
            "vibration_z": round(random.uniform(0.95, 1.05), 3),
            "thermal_grid": json.dumps(grid),
            "fault_type": "THERMAL_OVERHEAT",
            "label": -1,
        }

    if mode == "BEARING_VIBRATION":
        ambient = random.uniform(31.5, 33.5)
        grid = make_thermal_grid(ambient=ambient, hotspot_boost=random.uniform(5.0, 7.5), hot_row=4, hot_col=4)
        max_g = max(max(r) for r in grid)
        return {
            "timestamp": ts,
            "surface_temperature": round(max_g - random.uniform(0.3, 0.9), 2),
            "current": round(random.uniform(0.52, 0.68), 3),
            "rpm": round(random.uniform(860.0, 945.0), 1),
            "vibration_x": round(random.uniform(0.55, 1.15), 3),
            "vibration_y": round(random.uniform(0.50, 1.10), 3),
            "vibration_z": round(random.uniform(1.15, 1.65), 3),
            "thermal_grid": json.dumps(grid),
            "fault_type": "BEARING_VIBRATION",
            "label": -1,
        }

    if mode == "ELECTRICAL_OVERLOAD":
        ambient = random.uniform(33.5, 36.5)
        grid = make_thermal_grid(ambient=ambient, hotspot_boost=random.uniform(8.0, 12.0), hot_row=2, hot_col=4)
        max_g = max(max(r) for r in grid)
        return {
            "timestamp": ts,
            "surface_temperature": round(max_g - random.uniform(0.4, 1.1), 2),
            "current": round(random.uniform(1.15, 1.85), 3),
            "rpm": round(random.uniform(520.0, 760.0), 1),
            "vibration_x": round(random.uniform(0.22, 0.48), 3),
            "vibration_y": round(random.uniform(0.20, 0.45), 3),
            "vibration_z": round(random.uniform(1.02, 1.25), 3),
            "thermal_grid": json.dumps(grid),
            "fault_type": "ELECTRICAL_OVERLOAD",
            "label": -1,
        }

    # CRITICAL_COMBINED_FAULT
    ambient = random.uniform(37.5, 42.0)
    grid = make_thermal_grid(ambient=ambient, hotspot_boost=random.uniform(14.0, 20.0), hot_row=3, hot_col=4)
    max_g = max(max(r) for r in grid)
    return {
        "timestamp": ts,
        "surface_temperature": round(max_g - random.uniform(0.5, 1.5), 2),
        "current": round(random.uniform(1.45, 2.10), 3),
        "rpm": round(random.uniform(380.0, 620.0), 1),
        "vibration_x": round(random.uniform(0.75, 1.35), 3),
        "vibration_y": round(random.uniform(0.70, 1.30), 3),
        "vibration_z": round(random.uniform(1.25, 1.80), 3),
        "thermal_grid": json.dumps(grid),
        "fault_type": "CRITICAL_COMBINED_FAULT",
        "label": -1,
    }

def build_datasets():
    os.makedirs("data", exist_ok=True)
    start_time = datetime.now() - timedelta(minutes=25)
    plan = [
        ("NORMAL", 800),
        ("THERMAL_OVERHEAT", 100),
        ("BEARING_VIBRATION", 100),
        ("ELECTRICAL_OVERLOAD", 100),
        ("CRITICAL_COMBINED_FAULT", 100),
    ]
    all_rows = []
    normal_rows = []
    idx = 0
    for mode, count in plan:
        for _ in range(count):
            ts = (start_time + timedelta(seconds=idx)).strftime("%H:%M:%S")
            sample = generate_sample(mode, ts)
            all_rows.append(sample)
            if mode == "NORMAL":
                normal_rows.append({k: sample[k] for k in RAW_CSV_COLUMNS})
            idx += 1

    random.shuffle(all_rows)

    full_path = os.path.join("data", "sentinel_full_dataset.csv")
    with open(full_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FULL_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    normal_path = os.path.join("data", "real_normal_motor.csv")
    with open(normal_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(normal_rows)

    print(f"Saved {len(all_rows)} labeled rows to {full_path}")
    print(f"Saved {len(normal_rows)} normal rows to {normal_path}")

if __name__ == "__main__":
    build_datasets()
