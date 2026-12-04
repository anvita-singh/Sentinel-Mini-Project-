import sys
import os
import csv
import time
from collections import deque
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# Allow importing from sibling project folders
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from integration.schema import generate_mock_packet
from integration.sensor_reader import list_available_ports, ESP32SerialReader
from thermal_processing.thermal_heatmap import generate_thermal_heatmap

st.set_page_config(page_title="SENTINEL | Motor Health Monitor", layout="wide")

st.title("SENTINEL — Predictive Maintenance Dashboard")

if "history" not in st.session_state:
    st.session_state.history = deque(maxlen=30)
if "recorded_rows" not in st.session_state:
    st.session_state.recorded_rows = 0

# Exact 15 fused feature columns expected by Person 3's ML pipeline
CSV_COLUMNS = [
    "timestamp",
    "surface_temperature",
    "current",
    "rpm",
    "vibration_x",
    "vibration_y",
    "vibration_z",
    "vibration_mag",
    "thermal_max",
    "thermal_min",
    "thermal_mean",
    "thermal_std",
    "thermal_range",
    "hotspot_count",
    "center_vs_border_diff",
    "thermal_rate_of_change",
]

def append_row_to_csv(filepath: str, row_dict: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file_exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({col: row_dict[col] for col in CSV_COLUMNS})

# --- Sidebar: Data Source & Controls ---
st.sidebar.header("1. Data Source")
data_mode = st.sidebar.radio(
    "Select Input Mode",
    ["Simulated Stream (Testing)", "ESP32 USB Serial (Live Hardware)"]
)

selected_port = None
if data_mode == "ESP32 USB Serial (Live Hardware)":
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

st.sidebar.header("3. ML Dataset Recorder")
record_csv = st.sidebar.toggle("Record Dataset to CSV", value=False)
csv_path = st.sidebar.text_input("CSV Output Path", value="data/normal_motor_data.csv")
if record_csv:
    st.sidebar.success(f"Recording active... ({st.session_state.recorded_rows} rows saved)")
else:
    st.sidebar.caption(f"Total rows saved this session: {st.session_state.recorded_rows}")

dashboard_placeholder = st.empty()

def render_frame(packet: dict, source_label: str):
    grid = np.array(packet["thermal_grid"])

    # Run Person 2's OpenCV thermal image processing & feature extraction
    heatmap_rgb, thermal_feats = generate_thermal_heatmap(grid)

    vib_mag = round(float(np.sqrt(
        packet["vibration_x"]**2 +
        packet["vibration_y"]**2 +
        packet["vibration_z"]**2
    )), 4)

    # Combine all 15 fused features + timestamp into one clean dictionary
    fused_record = {
        "timestamp": packet["timestamp"],
        "surface_temperature": packet["surface_temperature"],
        "current": packet["current"],
        "rpm": packet["rpm"],
        "vibration_x": packet["vibration_x"],
        "vibration_y": packet["vibration_y"],
        "vibration_z": packet["vibration_z"],
        "vibration_mag": vib_mag,
        "thermal_max": thermal_feats["thermal_max"],
        "thermal_min": thermal_feats["thermal_min"],
        "thermal_mean": thermal_feats["thermal_mean"],
        "thermal_std": thermal_feats["thermal_std"],
        "thermal_range": thermal_feats["thermal_range"],
        "hotspot_count": thermal_feats["hotspot_count"],
        "center_vs_border_diff": thermal_feats["center_vs_border_diff"],
        "thermal_rate_of_change": thermal_feats["thermal_rate_of_change"],
    }

    # Save to CSV if recording toggle is ON
    if record_csv:
        append_row_to_csv(csv_path, fused_record)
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
        st.success(f"STATUS: NORMAL | Source: {source_label} | Last Update: {packet['timestamp']}{rec_badge}")

        # Row 1: Key Sensor Metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Surface Temp (DS18B20)", f"{packet['surface_temperature']} °C")
        c2.metric("Thermal Max (AMG8833)", f"{thermal_feats['thermal_max']} °C")
        c3.metric("Current (ACS712)", f"{packet['current']} A")
        c4.metric("Speed (A3144)", f"{packet['rpm']} RPM")
        c5.metric("Anomaly Score (ML)", "Pending Model")

        st.divider()

        # Row 2: OpenCV Smooth Heatmap + Raw 8x8 Grid + Extracted Features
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
                zmax=50,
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
            st.info("Ready for Person 3's Isolation Forest anomaly score.")

        st.divider()

        # Row 3: Live Historical Trend Graphs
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
            render_frame(generate_mock_packet(), "Simulated Stream")
            time.sleep(refresh_rate)
    else:
        render_frame(generate_mock_packet(), "Simulated Stream (Paused)")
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
                