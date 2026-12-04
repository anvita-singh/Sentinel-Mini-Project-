import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from feature_extraction import extract_features_dataframe, extract_features_from_packet, FEATURE_COLUMNS

MODEL_PATH = "models/sentinel_iforest.joblib"

def train_and_evaluate(csv_path="data/synthetic_motor_data.csv"):
    df = pd.read_csv(csv_path)

    # Split normal data (first 600 for training, remaining 200 for normal testing)
    normal_df = df[df["ground_truth"] == 1].reset_index(drop=True)
    anomaly_df = df[df["ground_truth"] == -1].reset_index(drop=True)

    train_df = normal_df.iloc[:600]
    test_df = pd.concat([normal_df.iloc[600:], anomaly_df], ignore_index=True)

    # Extract 10 fused features
    X_train = extract_features_dataframe(train_df)
    X_test = extract_features_dataframe(test_df)
    y_test = test_df["ground_truth"].values

    # Scale features so RPM (~1000) doesn't overpower current (~0.45A)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Isolation Forest on NORMAL baseline only
    model = IsolationForest(
        n_estimators=150,
        contamination=0.03,
        random_state=42
    )
    model.fit(X_train_scaled)

    # Evaluate on unseen test set (200 normal + 150 anomalies)
    preds = model.predict(X_test_scaled)
    print("\n--- SENTINEL Isolation Forest Evaluation ---")
    print("Confusion Matrix (Rows: True [-1, 1], Cols: Pred [-1, 1]):")
    print(confusion_matrix(y_test, preds, labels=[-1, 1]))
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Anomaly (-1)", "Normal (1)"]))

    # Save bundle (model + scaler + feature list) for live dashboard inference
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved trained model bundle to {MODEL_PATH}")

def predict_live_packet(packet: dict, artifact_path=MODEL_PATH) -> dict:
    """
    Function for Person 4's Streamlit dashboard to call on every live ESP32 reading.
    Returns anomaly score, status label, and extracted features.
    """
    artifact = joblib.load(artifact_path)
    features = extract_features_from_packet(packet)
    X = pd.DataFrame([features])[artifact["feature_columns"]]
    X_scaled = artifact["scaler"].transform(X)

    raw_score = float(artifact["model"].decision_function(X_scaled)[0])
    prediction = int(artifact["model"].predict(X_scaled)[0])

    if prediction == -1 and raw_score < -0.05:
        status = "ANOMALY DETECTED"
    elif prediction == -1 or raw_score < 0.02:
        status = "WARNING"
    else:
        status = "NORMAL"

    return {
        "status": status,
        "anomaly_score": round(raw_score, 4),
        "features": features
    }

if __name__ == "__main__":
    train_and_evaluate()