"""
SENTINEL USB Serial Reader
Discovers available COM ports and parses newline-delimited JSON packets from the ESP32.
"""

import json
import serial
import serial.tools.list_ports
from integration.schema import RAW_PACKET_KEYS


def list_available_ports() -> list[str]:
    """Returns a list of active COM port names on Windows (e.g., ['COM3', 'COM4'])."""
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]


class ESP32SerialReader:
    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    def connect(self) -> tuple[bool, str]:
        """Opens the serial connection to the ESP32."""
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            return True, f"Connected to {self.port} at {self.baudrate} baud"
        except serial.SerialException as e:
            return False, f"Could not open {self.port}: {e}"

    def read_packet(self) -> dict | None:
        """
        Reads one line from USB serial and parses it as JSON.
        Returns a validated dict matching RAW_PACKET_KEYS, or None if line is incomplete/invalid.
        """
        if not self.ser or not self.ser.is_open:
            return None

        try:
            raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line or not raw_line.startswith("{"):
                return None

            packet = json.loads(raw_line)

            # Verify all required sensor fields exist
            if not all(key in packet for key in RAW_PACKET_KEYS):
                return None

            return packet
        except (json.JSONDecodeError, serial.SerialException):
            return None

    def close(self):
        """Safely closes the serial port."""
        if self.ser and self.ser.is_open:
            self.ser.close()

            