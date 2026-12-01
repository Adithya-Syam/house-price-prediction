import csv
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

# Load data and turn words into numbers (same as before)
rows = list(csv.DictReader(open("Housing.csv")))
yes_no = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
numeric = ["area", "bedrooms", "bathrooms", "stories", "parking"]
features = numeric + yes_no + ["semi_furnished", "unfurnished"]

X, y = [], []
for r in rows:
    x = [float(r[c]) for c in numeric]
    x += [1.0 if r[c] == "yes" else 0.0 for c in yes_no]
    x += [1.0 if r["furnishingstatus"] == "semi-furnished" else 0.0,
          1.0 if r["furnishingstatus"] == "unfurnished" else 0.0]
    X.append(x)
    y.append(float(r["price"]))
X, y = np.array(X), np.array(y)


def evaluate(make_model, use_log):
    # 5-fold cross-validation: every house is tested once
    true, pred = [], []
    for train, test in KFold(5, shuffle=True, random_state=42).split(X):
        model = make_model()
        model.fit(X[train], np.log(y[train]) if use_log else y[train])
        p = model.predict(X[test])
        pred.append(np.exp(p) if use_log else p)
        true.append(y[test])
    t, p = np.concatenate(true), np.concatenate(pred)
    err = t - p
    r2 = 1 - np.sum(err ** 2) / np.sum((t - t.mean()) ** 2)
    return r2, np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err) / t) * 100


def forest():
    # 500 trees; min_samples_leaf=3 stops trees from memorising single houses
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=42, n_jobs=-1)


print(f"{'Model':34s} {'R2':>6s} {'Typical error':>15s} {'Avg % off':>10s}")
for name, make, log in [
    ("Linear regression + log(price)", LinearRegression, True),
    ("Random Forest", forest, False),
    ("Random Forest + log(price)", forest, True),
]:
    r2, rmse, mape = evaluate(make, log)
    print(f"{name:34s} {r2:6.3f} {rmse:15,.0f} {mape:9.1f}%")

# Which features the forest relied on most (trained on all houses)
rf = forest().fit(X, y)
print("\nFeature importance (share of the forest's decisions):")
for name, imp in sorted(zip(features, rf.feature_importances_), key=lambda t: -t[1]):
    print(f"  {name:16s} {imp * 100:5.1f}%")
