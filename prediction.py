import pandas as pd

RANGES = {"duration": (4, 72), "amount": (250, 18424), "age": (19, 75)}

CODES = {
    "status": range(1, 5), "credit_history": range(0, 5),
    "purpose": range(0, 11), "savings": range(1, 6),
    "employment_duration": range(1, 6), "installment_rate": range(1, 5),
    "other_debtors": range(1, 4), "present_residence": range(1, 5),
    "property": range(1, 5), "other_installment_plans": range(1, 4),
    "housing": range(1, 4), "number_credits": range(1, 5),
    "job": range(1, 5), "people_liable": range(1, 3),
    "telephone": range(1, 3),
}

def predict_risk(model, record):
    for col in list(RANGES) + list(CODES):
        if col not in record:
            raise ValueError(f"Missing field: {col}")
    for col, (low, high) in RANGES.items():
        if not low <= record[col] <= high:
            raise ValueError(f"{col} must be between {low} and {high}")
    for col, allowed in CODES.items():
        if record[col] not in allowed:
            raise ValueError(f"Invalid code for {col}: {record[col]}")

    row = pd.DataFrame([record])[list(model.feature_names_in_)]
    score = model.predict_proba(row)[0, 1]
    label = "Bad credit risk" if model.predict(row)[0] == 1 else "Good credit risk"
    return label, float(score)
