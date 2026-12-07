import sys
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from feature_extraction import extract_features_dataframe, FEATURE_COLUMNS

MODEL_PATH = "models/sentinel_iforest.joblib"

def retrain_on_real_normal_data(real_normal_csv: str, contamination: float = 0.03):
    """
    Trains the production SENTINEL Isolation Forest model exclusively on
    verified normal operating data collected from the physical OG-555 motor.
    """
    df = pd.read_csv(real_normal_csv)

    # Filter for normal rows if a ground_truth column exists; otherwise use all rows
    if "ground_truth" in df.columns:
        normal_df = df[df["ground_truth"] == 1].reset_index(drop=True)
    else:
        normal_df = df.dropna().reset_index(drop=True)

    if len(normal_df) < 100:
        raise ValueError(
            f"Found only {len(normal_df)} normal samples. "
            "Collect at least 200-300 normal samples (~3-5 minutes at 1 Hz) before training."
        )

    X_train = extract_features_dataframe(normal_df)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42
    )
    model.fit(X_train_scaled)

    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
        "training_samples": len(normal_df)
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Successfully retrained {MODEL_PATH} on {len(normal_df)} real normal motor samples.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 machine_learning/retrain_real_data.py <path_to_real_normal_csv>")
        sys.exit(1)
    retrain_on_real_normal_data(sys.argv[1])
