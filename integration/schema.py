import random
from datetime import datetime

REQUIRED_KEYS = [
    "timestamp",
    "surface_temperature",
    "current",
    "rpm",
    "vibration_x",
    "vibration_y",
    "vibration_z",
    "thermal_grid",
]

def validate_packet(packet: dict) -> bool:
    if not isinstance(packet, dict):
        return False
    for key in REQUIRED_KEYS:
        if key not in packet:
            return False
    grid = packet["thermal_grid"]
    if not isinstance(grid, list) or len(grid) != 8:
        return False
    return all(isinstance(row, list) and len(row) == 8 for row in grid)

def generate_mock_packet() -> dict:
    base_temp = round(random.uniform(33.0, 35.0), 2)
    grid = []
    for r in range(8):
        row = []
        for c in range(8):
            dist_from_center = abs(r - 3.5) + abs(c - 3.5)
            pixel_temp = base_temp + max(0.0, (4.0 - dist_from_center) * 0.4) + random.uniform(-0.3, 0.3)
            row.append(round(pixel_temp, 2))
        grid.append(row)

    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "surface_temperature": round(base_temp + random.uniform(-0.3, 0.4), 2),
        "current": round(random.uniform(0.40, 0.50), 3),
        "rpm": round(random.uniform(985.0, 1015.0), 1),
        "vibration_x": round(random.uniform(0.03, 0.08), 3),
        "vibration_y": round(random.uniform(0.03, 0.08), 3),
        "vibration_z": round(random.uniform(0.95, 1.02), 3),
        "thermal_grid": grid,
    }

