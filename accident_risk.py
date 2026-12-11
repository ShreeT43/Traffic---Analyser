"""
RoadRisk - Traffic Accident Risk Prediction
-------------------------------------------
Predicts whether a traffic accident is likely, using weather, traffic volume
and hour of day.

Usage
-----
    python accident_risk.py                          # EDA + model comparison + train + save
    python accident_risk.py --predict 3 280 19       # weather=3, volume=280, hour=19
"""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = "traffic_accident_data.csv"
OUTPUT_DIR = Path("outputs")
MODEL_PATH = Path("model") / "road_risk_model.joblib"

RAW_COLUMNS = ["weather", "traffic_volume", "hour", "is_accident"]
FEATURES = ["weather", "traffic_volume", "hour_sin", "hour_cos"]
TARGET = "is_accident"
RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# 1. Load and validate
# ----------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    df = df[RAW_COLUMNS].dropna().drop_duplicates().reset_index(drop=True)
    if not df["hour"].between(0, 23).all():
        raise ValueError("'hour' must be between 0 and 23")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("'is_accident' must be 0 or 1")
    return df


# ----------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour as a circle so 23:00 and 00:00 are treated as close together."""
    out = df.copy()
    angle = 2 * np.pi * out["hour"] / 24
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    return out


# ----------------------------------------------------------------------------
# 3. Exploratory data analysis
# ----------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\n=== Dataset overview ===")
    print(f"Rows: {len(df)} | Accident rate: {df[TARGET].mean():.0%}")
    print(df.describe().round(2))

    print("\n=== Accident rate by weather code ===")
    print(df.groupby("weather")[TARGET].agg(["count", "mean"]).round(2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    rate = df.groupby("weather")[TARGET].mean()
    axes[0].bar(rate.index.astype(str), rate.values, color="#c0392b")
    axes[0].set_title("Accident rate by weather code")
    axes[0].set_xlabel("Weather code")
    axes[0].set_ylabel("Accident rate")
    axes[0].set_ylim(0, 1)

    colors = df[TARGET].map({0: "#2980b9", 1: "#c0392b"})
    axes[1].scatter(df["traffic_volume"], df["hour"], c=colors, s=70)
    axes[1].set_title("Traffic volume vs hour (red = accident)")
    axes[1].set_xlabel("Traffic volume")
    axes[1].set_ylabel("Hour of day")

    for label, name, color in [(0, "No accident", "#2980b9"), (1, "Accident", "#c0392b")]:
        axes[2].hist(df.loc[df[TARGET] == label, "hour"], bins=range(0, 25, 3),
                     alpha=0.6, label=name, color=color)
    axes[2].set_title("Accidents by hour of day")
    axes[2].set_xlabel("Hour")
    axes[2].set_ylabel("Count")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_plots.png", dpi=150)
    plt.close()
    print(f"\nSaved EDA plots to {OUTPUT_DIR / 'eda_plots.png'}")


# ----------------------------------------------------------------------------
# 4. Model comparison
# ----------------------------------------------------------------------------
def build_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(random_state=RANDOM_STATE)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> dict:
    """Leave-one-out CV: the right choice for very small datasets (every row is
    predicted once by a model that never saw it)."""
    results = {}
    print("\n=== Model comparison (Leave-One-Out cross-validation) ===")
    for name, model in build_models().items():
        pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        acc = accuracy_score(y, pred)
        results[name] = acc
        print(f"\n{name}  |  accuracy = {acc:.2f}")
        print("Confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(y, pred))
        print(classification_report(y, pred, zero_division=0))
    return results


# ----------------------------------------------------------------------------
# 5. Train final model and predict
# ----------------------------------------------------------------------------
def train_and_save(X: pd.DataFrame, y: pd.Series, model_name: str):
    model = build_models()[model_name]
    model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "name": model_name}, MODEL_PATH)
    print(f"\nSaved '{model_name}' to {MODEL_PATH}")
    return model


def risk_label(probability: float) -> str:
    if probability < 0.33:
        return "LOW"
    if probability < 0.66:
        return "MEDIUM"
    return "HIGH"


def predict_risk(weather: int, traffic_volume: float, hour: int) -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model found. Run `python accident_risk.py` first.")
    bundle = joblib.load(MODEL_PATH)
    row = add_features(
        pd.DataFrame([{"weather": weather, "traffic_volume": traffic_volume, "hour": hour}])
    )
    prob = bundle["model"].predict_proba(row[bundle["features"]])[0][1]
    print(f"\nInput  : weather={weather}, traffic_volume={traffic_volume}, hour={hour}")
    print(f"Accident probability: {prob:.0%}  ->  Risk level: {risk_label(prob)}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Traffic accident risk prediction")
    parser.add_argument("--data", default=DATA_FILE, help="path to the CSV dataset")
    parser.add_argument("--predict", nargs=3, type=float,
                        metavar=("WEATHER", "TRAFFIC_VOLUME", "HOUR"),
                        help="predict risk for one situation using the saved model")
    args = parser.parse_args()

    if args.predict:
        w, v, h = args.predict
        predict_risk(int(w), v, int(h))
        return

    df = load_data(args.data)
    run_eda(df)

    data = add_features(df)
    X, y = data[FEATURES], data[TARGET]

    scores = evaluate_models(X, y)
    best = max(scores, key=scores.get)
    train_and_save(X, y, best)


if __name__ == "__main__":
    main()
