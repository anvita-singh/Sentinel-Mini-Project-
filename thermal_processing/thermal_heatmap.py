"""
SENTINEL — OpenCV Thermal Heatmap Generator
Converts an 8x8 AMG8833 grid into a smooth 256x256 color-mapped RGB image
with automatic hotspot annotation.
"""

import os
import sys
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from thermal_processing.thermal_features import ThermalFeatureExtractor


def generate_thermal_heatmap(
    thermal_grid: list[list[float]] | np.ndarray,
    output_size: int = 256,
    min_temp: float = 25.0,
    max_temp: float = 50.0,
    annotate_hotspot: bool = True,
) -> tuple[np.ndarray, dict]:
    grid = np.array(thermal_grid, dtype=np.float32)

    extractor = ThermalFeatureExtractor()
    features = extractor.extract(grid)

    # Normalize temperature values to 0–255 grayscale
    clipped = np.clip(grid, min_temp, max_temp)
    norm_8x8 = ((clipped - min_temp) / (max_temp - min_temp) * 255.0).astype(np.uint8)

    # Upscale 8x8 -> 256x256 with bicubic interpolation
    upscaled = cv2.resize(norm_8x8, (output_size, output_size), interpolation=cv2.INTER_CUBIC)

    # Apply Inferno infrared colormap
    heatmap_bgr = cv2.applyColorMap(upscaled, cv2.COLORMAP_INFERNO)

    if annotate_hotspot:
        cell_size = output_size // 8
        center_x = int((features["hotspot_col"] + 0.5) * cell_size)
        center_y = int((features["hotspot_row"] + 0.5) * cell_size)

        cv2.circle(heatmap_bgr, (center_x, center_y), 14, (255, 255, 255), 2)
        cv2.drawMarker(
            heatmap_bgr,
            (center_x, center_y),
            (255, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=12,
            thickness=1,
        )

        label = f"MAX: {features['thermal_max']:.1f}C"
        text_x = min(center_x + 16, output_size - 115)
        text_y = max(center_y - 10, 20)
        cv2.putText(
            heatmap_bgr,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return heatmap_rgb, features


if __name__ == "__main__":
    from integration.schema import generate_mock_packet

    sample = generate_mock_packet()
    img_rgb, stats = generate_thermal_heatmap(sample["thermal_grid"])

    print("Extracted Thermal Features:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("SENTINEL - OpenCV Interpolated Thermal Heatmap", img_bgr)
    print("\nClick the image window and press any key to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    