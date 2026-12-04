import random
from datetime import datetime

RAW_PACKET_KEYS = [
    "timestamp",
    "surface_temperature",
    "current",
    "rpm",
    "vibration_x",
    "vibration_y",
    "vibration_z",
    "thermal_grid",
]

REQUIRED_KEYS = RAW_PACKET_KEYS

def validate_packet(packet: dict) -> bool:
    if not isinstance(packet, dict):
        return False
    for key in RAW_PACKET_KEYS:
        if key not in packet:
            return False
    grid = packet["thermal_grid"]
    if not isinstance(grid, list) or len(grid) != 8:
        return False
    return all(isinstance(row, list) and len(row) == 8 for row in grid)

def generate_mock_packet() -> dict:
    ambient_temp = round(random.uniform(30.4, 31.2), 2)
    grid = []
    for r in range(8):
        row = []
        for c in range(8):
            dist_from_center = abs(r - 3.5) + abs(c - 3.5)
            pixel_temp = ambient_temp + max(0.0, (4.5 - dist_from_center) * 0.85) + random.uniform(-0.25, 0.25)
            row.append(round(pixel_temp, 2))
        grid.append(row)

    max_grid = max(max(row) for row in grid)
    return {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "surface_temperature": round(max_grid - random.uniform(0.2, 0.6), 2),
        "current": round(random.uniform(0.42, 0.47), 3),
        "rpm": round(random.uniform(985.0, 1005.0), 1),
        "vibration_x": round(random.uniform(0.03, 0.07), 3),
        "vibration_y": round(random.uniform(0.03, 0.07), 3),
        "vibration_z": round(random.uniform(0.97, 1.01), 3),
        "thermal_grid": grid,
    }