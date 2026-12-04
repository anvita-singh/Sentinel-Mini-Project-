"""
SENTINEL Shared Data Contract
All 4 modules (Hardware, Thermal, ML, Dashboard) follow these exact keys.
"""

from datetime import datetime
import numpy as np

RAW_PACKET_KEYS = [
    "timestamp",            # str: "HH:MM:SS"
    "surface_temperature",  # float: DS18B20 reading in °C
    "current",              # float: ACS712 reading in Amps
    "rpm",                  # float: A3144 calculated RPM
    "vibration_x",          # float: MPU6050 X-axis acceleration (g)
    "vibration_y",          # float: MPU6050 Y-axis acceleration (g)
    "vibration_z",          # float: MPU6050 Z-axis acceleration (g)
    "thermal_grid"          # list[list[float]]: 8x8 matrix (64 values in °C)
]

def generate_mock_packet() -> dict:
    """Generates one realistic simulated sensor packet for testing before hardware is ready."""
    base_grid = np.random.normal(loc=30.5, scale=0.6, size=(8, 8))
    base_grid[3:5, 3:5] += np.random.uniform(2.5, 4.5)  # Simulated motor core hotspot

    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "surface_temperature": round(float(np.random.normal(34.2, 0.3)), 2),
        "current": round(float(np.random.normal(0.45, 0.02)), 3),
        "rpm": round(float(np.random.normal(1480, 12)), 1),
        "vibration_x": round(float(np.random.normal(0.05, 0.01)), 3),
        "vibration_y": round(float(np.random.normal(0.04, 0.01)), 3),
        "vibration_z": round(float(np.random.normal(0.98, 0.02)), 3),
        "thermal_grid": np.round(base_grid, 2).tolist()
    }
