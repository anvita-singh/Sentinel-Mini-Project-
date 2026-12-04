import json
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "surface_temperature",
    "current",
    "rpm",
    "vib_magnitude",
    "thermal_max",
    "thermal_mean",
    "thermal_std",
    "thermal_range",
    "hotspot_count",
    "temp_diff_surface_vs_thermal"
]

def extract_features_from_packet(packet: dict) -> dict:
    """
    Converts a single raw sensor dictionary (from ESP32 JSON or CSV row)
    into a flat dictionary of engineered sensor-fusion features.
    """
    grid_raw = packet["thermal_grid"]
    if isinstance(grid_raw, str):
        grid = np.array(json.loads(grid_raw), dtype=float)
    else:
        grid = np.array(grid_raw, dtype=float)

    # 1. Vibration magnitude (combines X, Y, Z acceleration into total movement)
    vx = float(packet["vibration_x"])
    vy = float(packet["vibration_y"])
    vz = float(packet["vibration_z"])
    vib_magnitude = float(np.sqrt(vx**2 + vy**2 + vz**2))

    # 2. Thermal array statistics (from the 8x8 AMG8833 grid)
    thermal_max = float(np.max(grid))
    thermal_mean = float(np.mean(grid))
    thermal_min = float(np.min(grid))
    thermal_std = float(np.std(grid))
    thermal_range = thermal_max - thermal_min

    # Count pixels significantly hotter than the frame average (+3.0°C threshold)
    hotspot_count = int(np.sum(grid > (thermal_mean + 3.0)))

    # 3. Sensor-fusion cross-check (DS18B20 contact temp vs AMG8833 max temp)
    surface_temp = float(packet["surface_temperature"])
    temp_diff = abs(surface_temp - thermal_max)

    return {
        "surface_temperature": surface_temp,
        "current": float(packet["current"]),
        "rpm": float(packet["rpm"]),
        "vib_magnitude": round(vib_magnitude, 4),
        "thermal_max": round(thermal_max, 2),
        "thermal_mean": round(thermal_mean, 2),
        "thermal_std": round(thermal_std, 3),
        "thermal_range": round(thermal_range, 2),
        "hotspot_count": hotspot_count,
        "temp_diff_surface_vs_thermal": round(temp_diff, 2),
    }

def extract_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Applies feature extraction across an entire Pandas DataFrame."""
    feature_rows = [extract_features_from_packet(row) for _, row in df.iterrows()]
    return pd.DataFrame(feature_rows)[FEATURE_COLUMNS]