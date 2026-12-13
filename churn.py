"""Prepare customer data and fit an interpretable churn model."""
from io import BytesIO
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

IBM_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORY = ["Contract", "InternetService", "TechSupport", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORY


def demo_data():
    rng = np.random.default_rng(42)
    n = 1200
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(22, 115, n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.40, .45, .15])
    support = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n))
    payment = rng.choice(["Electronic check", "Mailed check", "Credit card (automatic)"], n)
    log_odds = (-1.25 + 1.35 * (contract == "Month-to-month") - .035 * tenure
                + .026 * (monthly - 65) + .65 * (support == "No")
                + .40 * (payment == "Electronic check"))
    churn = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame({
        "customerID": [f"DEMO-{i:04}" for i in range(n)], "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": (monthly * tenure).round(2),
        "Contract": contract, "InternetService": internet, "TechSupport": support,
        "PaymentMethod": payment, "Churn": np.where(churn, "Yes", "No"),
    })


def read_csv(raw):
    return pd.read_csv(BytesIO(raw), dtype={"customerID": str})


def fetch_ibm():
    with urlopen(IBM_URL, timeout=12) as response:
        return read_csv(response.read())


def prepare(frame):
    missing = [name for name in FEATURES + ["customerID"] if name not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    ids = frame["customerID"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Use one row per customer with a unique, nonblank customerID.")
    data = frame[FEATURES].copy()
    for name in NUMERIC:
        data[name] = pd.to_numeric(data[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for name in CATEGORY:
        values = data[name].astype("string").str.strip().replace("", pd.NA)
        data[name] = values.fillna("Unknown").astype(str)
    return data, ids


def train(frame):
    x, _ = prepare(frame)
    if "Churn" not in frame:
        raise ValueError("Training data needs a Churn column with Yes/No labels.")
    y = frame["Churn"].astype("string").str.strip().str.lower().map({"yes": 1, "no": 0})
    if y.isna().any() or len(y.value_counts()) != 2 or y.value_counts().min() < 8:
        raise ValueError("Use Yes/No labels with at least eight examples of each class.")
    if x[NUMERIC].isna().all().any():
        raise ValueError("Each numeric feature needs usable training values.")
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=.25, random_state=42, stratify=y
    )
    transform = ColumnTransformer([
        ("number", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                 StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORY),
    ], verbose_feature_names_out=False)
    model = make_pipeline(transform, LogisticRegression(max_iter=1000))
    model.fit(train_x, train_y)
    return model, test_y, model.predict_proba(test_x)[:, 1]


def evaluate(labels, probabilities, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, probabilities >= threshold, labels=[0, 1]).ravel()
    return {
        "ROC AUC": roc_auc_score(labels, probabilities),
        "Average precision": average_precision_score(labels, probabilities),
        "Precision": tp / (tp + fp) if tp + fp else 0,
        "Recall": tp / (tp + fn) if tp + fn else 0,
    }, [[tn, fp], [fn, tp]]


def explain(model, row):
    transform, estimator = model.steps[0][1], model.steps[1][1]
    effects = transform.transform(row)[0] * estimator.coef_[0]
    ranked = pd.Series(effects, index=transform.get_feature_names_out(), name="Log-odds contribution")
    return ranked.loc[ranked.abs().nlargest(6).index]
