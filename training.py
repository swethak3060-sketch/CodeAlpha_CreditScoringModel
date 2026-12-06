from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from preprocessing import add_features

BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "dataset" / "credit_data.csv")

X = df.drop(columns=["credit_risk", "personal_status_sex", "foreign_worker"])
y = (df["credit_risk"] == 0).astype(int)  # 1 = bad
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

numerical = ["duration", "amount", "age", "monthly_amount"]
categorical = [c for c in X.columns if c not in ["duration", "amount", "age"]]
prep = Pipeline([
    ("features", FunctionTransformer(add_features)),
    ("columns", ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])),
])

# Settings chosen by 5-fold cross-validation in the notebook
classifiers = {
    "Logistic Regression": LogisticRegression(
        C=0.1, max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=40,
        class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5,
        class_weight="balanced", random_state=42),
}

rows = {}
for name, clf in classifiers.items():
    model = Pipeline([("prep", prep), ("model", clf)]).fit(X_train, y_train)
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "cost": (5 * fn + fp) / len(y_test),
    }
    if name == "Logistic Regression":
        joblib.dump(model, BASE / "models" / "credit_model.pkl")

results = pd.DataFrame(rows).T.round(3)
results.to_csv(BASE / "models" / "test_results.csv")
print(results)
