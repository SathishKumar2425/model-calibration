"""
Model calibration: does a predicted probability of 0.8 mean 80%?

Practice project. A model can rank customers well (good ROC-AUC) and still
report probabilities you cannot act on - "80% likely to churn" on a group
that churns 50% of the time. This script measures that gap with Expected
Calibration Error (ECE) and reliability diagrams, then fixes it with Platt
scaling (sigmoid) and isotonic regression.

Dataset: IBM Telco customer churn - 7,043 customers, 26.5% churn. The
imbalance is the point: with a 26.5% base rate, a model that is overconfident
sends retention offers to the wrong people.

Run:  python calibrate.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/Telco-Customer-Churn.csv"
SEED = 42
N_BINS = 10


def load_data():
    df = pd.read_csv(DATA_PATH).drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["Churn"])
    return X, y


def make_preprocessor(X):
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def expected_calibration_error(y_true, proba, n_bins=N_BINS):
    """Weighted average gap between mean confidence and observed accuracy."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(proba, edges[1:-1])
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(proba)) * abs(proba[mask].mean() - y_true[mask].mean())
    return ece


def evaluate(name, y_true, proba):
    return {
        "name": name,
        "ece": expected_calibration_error(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "logloss": log_loss(y_true, proba),
        "auc": roc_auc_score(y_true, proba),
    }


def main():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    print(f"Train {len(y_tr)} / test {len(y_te)}  churn rate {y.mean():.3f}")

    pre = make_preprocessor(X)
    base_models = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "KNN (k=25)": KNeighborsClassifier(n_neighbors=25),
    }

    results, curves = [], {}
    for name, model in base_models.items():
        pipe = Pipeline([("prep", pre), ("model", model)]).fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        results.append(evaluate(f"{name}: raw", y_te, p))
        curves[f"{name}: raw"] = calibration_curve(y_te, p, n_bins=N_BINS, strategy="quantile")

        for method in ("sigmoid", "isotonic"):
            cal = Pipeline([
                ("prep", pre),
                ("cal", CalibratedClassifierCV(model, method=method, cv=5)),
            ]).fit(X_tr, y_tr)
            p_cal = cal.predict_proba(X_te)[:, 1]
            results.append(evaluate(f"{name}: {method}", y_te, p_cal))
            curves[f"{name}: {method}"] = calibration_curve(
                y_te, p_cal, n_bins=N_BINS, strategy="quantile"
            )

    print(f"\n{'Model':36s} {'ECE':>7s} {'Brier':>7s} {'LogLoss':>8s} {'AUC':>7s}")
    for r in results:
        print(f"{r['name']:36s} {r['ece']:7.4f} {r['brier']:7.4f} "
              f"{r['logloss']:8.4f} {r['auc']:7.4f}")

    # --- Reliability diagrams: raw vs calibrated, one panel per model ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, name in zip(axes, base_models):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for variant, style in [
            (f"{name}: raw", "o-"),
            (f"{name}: sigmoid", "s-"),
            (f"{name}: isotonic", "^-"),
        ]:
            frac_pos, mean_pred = curves[variant]
            ax.plot(mean_pred, frac_pos, style, markersize=4, lw=1.2,
                    label=variant.replace(name + ": ", ""))
        ax.set_title(name)
        ax.set_xlabel("Mean predicted probability")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Observed churn rate")
    fig.suptitle("Reliability diagrams on the churn test set (quantile bins)")
    fig.tight_layout()
    fig.savefig("reliability_diagram.png", dpi=140)
    print("\nSaved reliability_diagram.png")


if __name__ == "__main__":
    main()
