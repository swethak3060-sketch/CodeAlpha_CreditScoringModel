def add_features(X):
    X = X.copy()
    X["monthly_amount"] = X["amount"] / X["duration"]
    return X
