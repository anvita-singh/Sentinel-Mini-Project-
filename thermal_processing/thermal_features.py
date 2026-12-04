"""
SENTINEL — Thermal Feature Extraction & Hotspot Detection
Accepts an 8x8 temperature grid (°C) and returns quantitative features for ML & Dashboard.
"""

import numpy as np


class ThermalFeatureExtractor:
    def __init__(self, hotspot_offset_c: float = 3.0):
        self.hotspot_offset_c = hotspot_offset_c
        self.prev_mean_temp: float | None = None

    def extract(self, thermal_grid: list[list[float]] | np.ndarray) -> dict:
        grid = np.array(thermal_grid, dtype=np.float32)
        if grid.shape != (8, 8):
            raise ValueError(f"Expected 8x8 thermal grid, got shape {grid.shape}")

        t_max = float(np.max(grid))
        t_min = float(np.min(grid))
        t_mean = float(np.mean(grid))
        t_std = float(np.std(grid))
        t_range = round(t_max - t_min, 3)

        # Locate exact (row, col) of hottest pixel (0 to 7)
        max_idx = np.unravel_index(np.argmax(grid), grid.shape)
        hotspot_row, hotspot_col = int(max_idx[0]), int(max_idx[1])

        # Count pixels significantly hotter than average
        threshold = t_mean + self.hotspot_offset_c
        hotspot_count = int(np.sum(grid >= threshold))

        # Compare center 4x4 region vs outer 48 border pixels
        center_region = grid[2:6, 2:6]
        center_mean = float(np.mean(center_region))
        border_mean = float((np.sum(grid) - np.sum(center_region)) / 48.0)
        center_vs_border_diff = round(center_mean - border_mean, 3)

        # Frame-to-frame temperature change
        if self.prev_mean_temp is None:
            thermal_rate_of_change = 0.0
        else:
            thermal_rate_of_change = round(t_mean - self.prev_mean_temp, 3)
        self.prev_mean_temp = t_mean

        return {
            "thermal_max": round(t_max, 2),
            "thermal_min": round(t_min, 2),
            "thermal_mean": round(t_mean, 2),
            "thermal_std": round(t_std, 3),
            "thermal_range": t_range,
            "hotspot_count": hotspot_count,
            "hotspot_row": hotspot_row,
            "hotspot_col": hotspot_col,
            "center_vs_border_diff": center_vs_border_diff,
            "thermal_rate_of_change": thermal_rate_of_change,
        }
    