from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    fbeta_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "machineguard_model.pkl"

FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

TARGET = "Machine failure"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python download_data.py` from the project root first."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing expected columns: {missing}\nFound columns: {df.columns.tolist()}"
        )

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)

    # 60% train, 20% validation, 20% final test; preserve failure ratio.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )

    categorical_features = ["Type"]

    numeric_features = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]
    preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numerical", "passthrough", numeric_features),
    ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )

    print("Training model...")
    model.fit(X_train, y_train)
    print("Training completed.")

    # Choose threshold on validation data only.
    val_probs = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, val_probs)

    if len(thresholds) == 0:
        best_threshold = 0.5
    else:
        f2_scores = []
        for threshold in thresholds:
            val_preds = (val_probs >= threshold).astype(int)
            f2_scores.append(fbeta_score(y_val, val_preds, beta=2, zero_division=0))
        best_threshold = float(thresholds[int(np.argmax(f2_scores))])

    print(f"Selected validation threshold: {best_threshold:.4f}")

    # Final evaluation on untouched test set.
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    print("\nTest classification report:")
    print(classification_report(y_test, test_preds, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, test_preds))
    print(f"Average precision (PR-AUC): {average_precision_score(y_test, test_probs):.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "threshold": best_threshold, "features": FEATURES},
        MODEL_PATH,
    )
    print(f"\nModel saved successfully to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
