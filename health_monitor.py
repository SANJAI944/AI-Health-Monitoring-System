"""Interactive classification exercise using fictional data by default."""

from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


FEATURES = ["Age", "BloodPressure", "GlucoseLevel", "Cholesterol",
            "BMI", "Smoking", "Exercise", "FamilyHistory"]


def demo_data():
    """Generate fictional values and arbitrary classes with no clinical meaning."""
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.integers(1, 100, (60, 5)), columns=FEATURES[:5])
    data[FEATURES[5:]] = rng.integers(0, 2, (60, 3))
    data["DemoGroup"] = rng.permutation(["A", "B", "C"] * 20)
    return data


def train(data):
    if data.shape[1] < 2 or len(data) < 5 or data.isna().any().any():
        raise ValueError("Provide at least five complete rows, numeric features and a final label.")
    X = data.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    y = data.iloc[:, -1].astype(str).str.strip()
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Every feature must be a finite number.")
    if y.eq("").any() or y.nunique() < 2:
        raise ValueError("Provide at least two distinct, nonempty class labels.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    if y_train.nunique() != y.nunique():
        raise ValueError("Training split is missing a class. Add more examples.")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


def chatbot(model):
    print("Educational simulation only. Use fictional inputs. Type q to quit.")
    values = {}
    for feature in model.feature_names_in_:
        while True:
            raw = input(f"Enter {feature}: ").strip()
            if raw.lower() == "q":
                return
            try:
                value = float(raw)
                if isfinite(value):
                    values[feature] = value
                    break
            except ValueError:
                pass
            print("Enter a finite number or q.")
    label = model.predict(pd.DataFrame([values]))[0]
    print(f"Model class: {label} (exercise only, no medical interpretation).")


def main():
    path = Path("dataset.csv")
    if path.is_file():
        print("Reading dataset.csv")
        data = pd.read_csv(path)
    else:
        print("Demo mode: random groups A, B and C have no health meaning.")
        data = demo_data()
    model, X_test, y_test = train(data)
    print(f"Held-out rows: {len(y_test)}")
    if path.is_file():
        print(f"Example classification accuracy: {model.score(X_test, y_test):.2%}")
    chatbot(model)


if __name__ == "__main__":
    main()
