import sys
import os
import csv
import json
import time
from collections import deque
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# Allow importing from sibling project folders (including Person 3's internal imports)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ML_DIR = os.path.join(ROOT_DIR, "machine_learning")
sys.path.extend([ROOT_DIR, ML_DIR])

from integration.schema import generate_mock_packet
from integration.sensor_reader import list_available_ports, ESP32SerialReader
from thermal_processing.thermal_heatmap import generate_thermal_heatmap
from machine_learning.feature_extraction import extract_features_from_packet
from machine_learning.retrain_real_data import retrain_on_real_normal_data, MODEL_PATH

st.set_page_config(page_title="SENTINEL | Motor Health Monitor", layout="wide")
st.title("SENTINEL — Predictive Maintenance Dashboard")

if "history" not in st.session_state:
    st.session_state.history = deque(maxlen=30)
if "recorded_rows" not in st.session_state:
    st.session_state.recorded_rows = 0

@st.cache_resource
def load_ml_artifact(model_path: str):
    if os.path.isfile(model_path):
        return joblib.load(model_path)
    return None

artifact = load_ml_artifact(MODEL_PATH)

def score_packet_fast(packet: dict, loaded_artifact: dict) -> dict:
    """Runs Person 3's exact feature extraction & Isolation Forest scoring without disk reload lag."""
    if loaded_artifact is None:
        return {"status": "UNTRAINED", "anomaly_score": 0.0, "features": {}}

    features = extract_features_from_packet(packet)
    X = pd.DataFrame([features])[loaded_artifact["feature_columns"]]
    X_scaled = loaded_artifact["scaler"].transform(X)

    raw_score = float(loaded_artifact["model"].decision_function(X_scaled)[0])
    prediction = int(loaded_artifact["model"].predict(X_scaled)[0])

    surf_temp = float(packet.get("surface_temperature", 0.0))
    curr = float(packet.get("current", 0.0))
    vx = float(packet.get("vibration_x", 0.0))
    vy = float(packet.get("vibration_y", 0.0))
    vz = float(packet.get("vibration_z", 9.81))
    vib_delta = abs((vx**2 + vy**2 + vz**2) ** 0.5 - 9.81)
    grid = packet.get("thermal_grid") or [[25.0]]
    flat_grid = [float(val) for row in grid for val in row]
    max_grid = max(flat_grid) if flat_grid else 25.0
    spread_grid = (max_grid - (sum(flat_grid) / len(flat_grid))) if flat_grid else 0.0

    if surf_temp > 33.0:
        status = "OVERHEATING"
    elif max_grid > 32.0 or spread_grid > 4.5:
        status = "THERMAL HOTSPOT"
    elif curr > 0.55:
        status = "OVERCURRENT / STALL"
    elif vib_delta > 1.5:
        status = "HIGH VIBRATION"
    elif curr < 0.08:
        status = "POWER LOSS / STOPPED"
    elif prediction == -1 and raw_score < -0.05:
        status = "ANOMALY DETECTED"
    elif prediction == -1 or raw_score < 0.02:
        status = "WARNING"
    else:
        status = "NORMAL"

    return {
        "status": status,
        "anomaly_score": round(raw_score, 4),
        "features": features,
    }

# Raw packet columns expected by Person 3's extract_features_dataframe()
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

def append_packet_to_csv(filepath: str, packet: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file_exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    row = {
        "timestamp": packet["timestamp"],
        "surface_temperature": packet["surface_temperature"],
        "current": packet["current"],
        "rpm": packet["rpm"],
        "vibration_x": packet["vibration_x"],
        "vibration_y": packet["vibration_y"],
        "vibration_z": packet["vibration_z"],
        "thermal_grid": json.dumps(packet["thermal_grid"]),
    }
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

# --- Sidebar Controls ---
st.sidebar.header("1. Data Source")
data_mode = st.sidebar.radio(
    "Select Input Mode",
    ["Simulated Stream (Testing)", "ESP32 USB Serial (Live Hardware)"]
)

selected_port = None
simulate_fault = False
if data_mode == "Simulated Stream (Testing)":
    simulate_fault = st.sidebar.checkbox("Inject Simulated Motor Fault", value=False)
else:
    ports = list_available_ports()
    if ports:
        selected_port = st.sidebar.selectbox("Select ESP32 COM Port", ports)
    else:
        st.sidebar.warning("No COM ports detected. Plug in the ESP32 USB cable and click Refresh.")
    if st.sidebar.button("Refresh COM Ports"):
        st.rerun()

st.sidebar.header("2. Stream Controls")
run_live = st.sidebar.toggle("Start Live Stream", value=True)
refresh_rate = st.sidebar.slider("Refresh Interval (seconds)", 0.2, 3.0, 1.0, 0.2)

st.sidebar.header("3. ML Dataset & Calibration")
record_csv = st.sidebar.toggle("Record Raw Packets to CSV", value=False)
csv_path = st.sidebar.text_input("CSV Output Path", value="data/real_normal_motor.csv")
if record_csv:
    st.sidebar.success(f"Recording active... ({st.session_state.recorded_rows} rows saved)")
else:
    st.sidebar.caption(f"Rows saved this session: {st.session_state.recorded_rows}")

if st.sidebar.button("Retrain ML Model on Real CSV"):
    try:
        retrain_on_real_normal_data(csv_path)
        st.cache_resource.clear()
        st.sidebar.success("Model retrained & saved to models/sentinel_iforest.joblib!")
        st.rerun()
    except Exception as e:
        st.sidebar.error(str(e))

dashboard_placeholder = st.empty()

def apply_fault_injection(packet: dict) -> dict:
    """Simulates combined overheating + current spike + vibration imbalance (OG-555 fault)."""
    pkt = packet.copy()
    pkt["surface_temperature"] = round(pkt["surface_temperature"] + 18.0, 2)
    pkt["current"] = round(pkt["current"] + 1.25, 2)
    pkt["rpm"] = max(350, int(pkt["rpm"] - 420))
    pkt["vibration_x"] = round(pkt["vibration_x"] + 0.95, 3)
    pkt["vibration_y"] = round(pkt["vibration_y"] + 0.85, 3)
    grid = np.array(pkt["thermal_grid"], dtype=float)
    grid[2:6, 2:6] += 16.0
    pkt["thermal_grid"] = np.round(grid, 2).tolist()
    return pkt

def render_frame(packet: dict, source_label: str):
    grid = np.array(packet["thermal_grid"])

    # Person 2: OpenCV bicubic interpolation & hotspot feature extraction
    heatmap_rgb, thermal_feats = generate_thermal_heatmap(grid)

    # Person 3: Isolation Forest anomaly scoring
    ml_result = score_packet_fast(packet, artifact)
    health_status = ml_result["status"]
    anomaly_score = ml_result["anomaly_score"]

    vib_mag = round(float(np.sqrt(
        packet["vibration_x"]**2 +
        packet["vibration_y"]**2 +
        packet["vibration_z"]**2
    )), 4)

    if record_csv:
        append_packet_to_csv(csv_path, packet)
        st.session_state.recorded_rows += 1

    st.session_state.history.append({
        "Time": packet["timestamp"],
        "Surface Temp (°C)": packet["surface_temperature"],
        "Thermal Max (°C)": thermal_feats["thermal_max"],
        "Current (A)": packet["current"],
        "RPM": packet["rpm"],
        "Vibration Mag (g)": vib_mag
    })
    hist_df = pd.DataFrame(st.session_state.history)

    with dashboard_placeholder.container():
        rec_badge = " | 🔴 RECORDING CSV" if record_csv else ""
        banner_text = f"STATUS: {health_status} | Source: {source_label} | Last Update: {packet['timestamp']}{rec_badge}"

        if health_status in ("ANOMALY DETECTED", "OVERHEATING", "THERMAL HOTSPOT", "OVERCURRENT / STALL", "HIGH VIBRATION", "POWER LOSS / STOPPED"):
            st.error(f"🚨 {banner_text}")
        elif health_status in ("WARNING", "UNTRAINED"):
            st.warning(f"⚠️ {banner_text}")
        else:
            st.success(f"✅ {banner_text}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Surface Temp (DS18B20)", f"{packet['surface_temperature']} °C")
        c2.metric("Thermal Max (AMG8833)", f"{thermal_feats['thermal_max']} °C")
        c3.metric("Current (ACS712)", f"{packet['current']} A")
        c4.metric("Speed (A3144)", f"{packet['rpm']} RPM")
        c5.metric(
            "Anomaly Score (ML)",
            f"{anomaly_score:+.4f}",
            delta=health_status,
            delta_color="normal" if health_status == "NORMAL" else "inverse"
        )

        st.divider()

        col_cv, col_raw, col_stats = st.columns([1.1, 1.1, 0.9])

        with col_cv:
            st.subheader("OpenCV Thermal Heatmap")
            st.image(
                heatmap_rgb,
                caption=f"Interpolated 256x256 | Peak at ({thermal_feats['hotspot_row']}, {thermal_feats['hotspot_col']})",
                width="stretch"
            )

        with col_raw:
            st.subheader("Raw 8x8 Sensor Matrix (°C)")
            fig = px.imshow(
                grid,
                color_continuous_scale="Inferno",
                zmin=25,
                zmax=55,
                labels=dict(color="°C"),
                text_auto=".1f"
            )
            fig.update_layout(height=340, margin=dict(l=5, r=5, t=5, b=5))
            st.plotly_chart(fig, width="stretch")

        with col_stats:
            st.subheader("Thermal & Vibration Features")
            st.write(f"**Mean Array Temp:** {thermal_feats['thermal_mean']} °C")
            st.write(f"**Temp Spread (Range):** {thermal_feats['thermal_range']} °C")
            st.write(f"**Hotspot Pixels:** {thermal_feats['hotspot_count']}")
            st.write(f"**Center vs Edge Diff:** {thermal_feats['center_vs_border_diff']} °C")
            st.write(f"**Vibration Mag:** {vib_mag:.3f} g")
            st.write(f"**ML Health State:** `{health_status}`")

        st.divider()

        st.subheader("Live Sensor Trends (Last 30 Readings)")
        g1, g2 = st.columns(2)
        with g1:
            fig_temp = px.line(
                hist_df,
                x="Time",
                y=["Surface Temp (°C)", "Thermal Max (°C)"],
                title="Temperature History"
            )
            fig_temp.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_temp, width="stretch")

        with g2:
            fig_curr = px.line(
                hist_df,
                x="Time",
                y=["Current (A)", "Vibration Mag (g)"],
                title="Current & Vibration Magnitude History"
            )
            fig_curr.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_curr, width="stretch")

# --- Execution Loop ---
if data_mode == "Simulated Stream (Testing)":
    if run_live:
        while True:
            pkt = generate_mock_packet()
            if simulate_fault:
                pkt = apply_fault_injection(pkt)
            render_frame(pkt, "Simulated Stream")
            time.sleep(refresh_rate)
    else:
        pkt = generate_mock_packet()
        if simulate_fault:
            pkt = apply_fault_injection(pkt)
        render_frame(pkt, "Simulated Stream (Paused)")
else:
    if not selected_port:
        st.warning("Connect the ESP32 via USB cable and select its COM port in the sidebar.")
    else:
        reader = ESP32SerialReader(port=selected_port, baudrate=115200)
        ok, msg = reader.connect()
        if not ok:
            st.error(msg)
        else:
            try:
                while run_live:
                    pkt = reader.read_packet()
                    if pkt:
                        render_frame(pkt, f"ESP32 ({selected_port})")
                    time.sleep(0.05)
            finally:
                reader.close()