"""
SENTINEL USB Serial Reader
Discovers available COM ports, normalizes ESP32 JSON packets, and handles port locks safely.
"""

import json
import time
from datetime import datetime
import serial
import serial.tools.list_ports
from integration.schema import RAW_PACKET_KEYS


def list_available_ports() -> list[str]:
    """Returns active COM port names, prioritizing USB-UART ESP32 ports over built-in ports."""
    ports = serial.tools.list_ports.comports()
    usb_ports = [p.device for p in ports if p.device not in ("COM3", "COM4")]
    other_ports = [p.device for p in ports if p.device in ("COM3", "COM4")]
    return usb_ports + other_ports


def normalize_esp32_packet(raw: dict) -> dict | None:
    """Maps ESP32 firmware keys into SENTINEL's unified RAW_PACKET_KEYS schema."""
    if not isinstance(raw, dict):
        return None

    mapped = {
        "timestamp": str(raw.get("timestamp") or datetime.now().strftime("%H:%M:%S")),
        "surface_temperature": float(raw.get("surface_temperature", raw.get("probe_temp_c", 0.0))),
        "current": float(raw.get("current", raw.get("current_a", 0.0))),
        "rpm": float(raw.get("rpm", 0.0)),
        "vibration_x": float(raw.get("vibration_x", raw.get("accel_x", 0.0))),
        "vibration_y": float(raw.get("vibration_y", raw.get("accel_y", 0.0))),
        "vibration_z": float(raw.get("vibration_z", raw.get("accel_z", 1.0))),
        "thermal_grid": raw.get("thermal_grid"),
    }

    if not isinstance(mapped["thermal_grid"], list) or len(mapped["thermal_grid"]) != 8:
        return None

    if all(k in mapped for k in RAW_PACKET_KEYS):
        return mapped
    return None


class ESP32SerialReader:
    _active_connections: dict[str, serial.Serial] = {}

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    def connect(self) -> tuple[bool, str]:
        """Opens or reuses the serial connection safely across Streamlit reruns."""
        existing = ESP32SerialReader._active_connections.get(self.port)
        if existing and existing.is_open:
            try:
                existing.close()
                time.sleep(0.15)
            except Exception:
                pass

        for attempt in range(3):
            try:
                self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
                ESP32SerialReader._active_connections[self.port] = self.ser
                return True, f"Connected to {self.port} at {self.baudrate} baud"
            except serial.SerialException as e:
                if attempt < 2:
                    time.sleep(0.3)
                else:
                    return False, f"Could not open {self.port}: {e}"
        return False, f"Could not open {self.port}"

    def read_packet(self) -> dict | None:
        """Reads one JSON line from USB serial and normalizes it to RAW_PACKET_KEYS."""
        if not self.ser or not self.ser.is_open:
            return None

        try:
            line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("{"):
                return None
            raw_packet = json.loads(line)
            return normalize_esp32_packet(raw_packet)
        except (json.JSONDecodeError, serial.SerialException, ValueError, TypeError):
            return None

    def close(self):
        """Safely closes the serial port and clears the cached handle."""
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        ESP32SerialReader._active_connections.pop(self.port, None)
