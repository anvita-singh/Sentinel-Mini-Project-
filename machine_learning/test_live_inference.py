import json
import numpy as np
from anomaly_detection import predict_live_packet

def run_inference_test():
    # 1. Simulated Normal Motor Packet
    normal_packet = {
        "timestamp": "2026-12-04 13:30:00",
        "surface_temperature": 33.8,
        "current": 0.44,
        "rpm": 985.0,
        "vibration_x": 0.04,
        "vibration_y": 0.05,
        "vibration_z": 1.01,
        "thermal_grid": np.full((8, 8), 32.1).tolist()
    }

    # 2. Simulated Overheating + Hotspot Packet
    overheat_packet = {
        "timestamp": "2026-12-04 13:30:05",
        "surface_temperature": 47.5,
        "current": 0.68,
        "rpm": 930.0,
        "vibration_x": 0.09,
        "vibration_y": 0.08,
        "vibration_z": 1.03,
        "thermal_grid": [
            [36, 36, 37, 37, 37, 36, 36, 36],
            [36, 38, 40, 41, 40, 38, 36, 36],
            [37, 40, 46, 48, 46, 40, 37, 36],
            [37, 41, 48, 50, 48, 41, 37, 36],
            [37, 40, 46, 48, 46, 40, 37, 36],
            [36, 38, 40, 41, 40, 38, 36, 36],
            [36, 36, 37, 37, 37, 36, 36, 36],
            [35, 36, 36, 36, 36, 36, 35, 35]
        ]
    }

    # 3. Simulated Heavy Mechanical Load Packet
    overload_packet = {
        "timestamp": "2026-12-04 13:30:10",
        "surface_temperature": 40.2,
        "current": 1.52,
        "rpm": 660.0,
        "vibration_x": 0.21,
        "vibration_y": 0.19,
        "vibration_z": 1.12,
        "thermal_grid": np.full((8, 8), 36.5).tolist()
    }

    test_cases = [
        ("Normal Running Motor", normal_packet),
        ("Thermal Hotspot Fault", overheat_packet),
        ("Mechanical Overload Fault", overload_packet),
    ]

    print("\n--- SENTINEL Live Packet Inference Verification ---")
    for name, packet in test_cases:
        result = predict_live_packet(packet)
        print(f"\nScenario: {name}")
        print(f"  Status        : {result['status']}")
        print(f"  Anomaly Score : {result['anomaly_score']}")
        print(f"  Key Features  : VibMag={result['features']['vib_magnitude']}, "
              f"ThermalMax={result['features']['thermal_max']}°C, "
              f"Hotspots={result['features']['hotspot_count']}")

if __name__ == "__main__":
    run_inference_test()