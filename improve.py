import csv
import numpy as np

# Load data and turn words into numbers (same as linear_regression.py)
rows = list(csv.DictReader(open("Housing.csv")))
yes_no = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
numeric = ["area", "bedrooms", "bathrooms", "stories", "parking"]

X, y = [], []
for r in rows:
    x = [float(r[c]) for c in numeric]
    x += [1.0 if r[c] == "yes" else 0.0 for c in yes_no]
    x += [1.0 if r["furnishingstatus"] == "semi-furnished" else 0.0,
          1.0 if r["furnishingstatus"] == "unfurnished" else 0.0]
    X.append(x)
    y.append(float(r["price"]))
X, y = np.array(X), np.array(y)
AREA = 0  # column index of area


def fit(X, y):
    A = np.column_stack([X, np.ones(len(y))])
    coefs, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coefs[:-1], coefs[-1]


def not_outlier(values):
    # Standard IQR rule: anything far above/below the middle 50% is an outlier
    q1, q3 = np.percentile(values, [25, 75])
    gap = 1.5 * (q3 - q1)
    return (values >= q1 - gap) & (values <= q3 + gap)


def evaluate(use_log, remove_outliers, folds=5):
    # Cross-validation: split houses into 5 groups, test on each group once
    idx = np.random.default_rng(42).permutation(len(y))
    groups = np.array_split(idx, folds)
    all_true, all_pred = [], []
    for k in range(folds):
        test = groups[k]
        train = np.concatenate([groups[j] for j in range(folds) if j != k])
        Xtr, ytr = X[train], y[train]

        # Outliers are removed only from the learning houses, never from the test
        if remove_outliers:
            keep = not_outlier(ytr) & not_outlier(Xtr[:, AREA])
            Xtr, ytr = Xtr[keep], ytr[keep]

        m, c = fit(Xtr, np.log(ytr) if use_log else ytr)
        pred = X[test] @ m + c
        if use_log:
            pred = np.exp(pred)  # back to normal price
        all_true.append(y[test])
        all_pred.append(pred)

    t, p = np.concatenate(all_true), np.concatenate(all_pred)
    err = t - p
    r2 = 1 - np.sum(err ** 2) / np.sum((t - t.mean()) ** 2)
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err) / t) * 100
    return r2, rmse, mape


print("All scores use 5-fold cross-validation (every house is tested once)\n")
print(f"{'Version':32s} {'R2':>6s} {'Typical error':>15s} {'Avg % off':>10s}")
for name, log, out in [
    ("1. Original model", False, False),
    ("2. + log(price)", True, False),
    ("3. + remove outliers", False, True),
    ("4. log(price) + remove outliers", True, True),
]:
    r2, rmse, mape = evaluate(log, out)
    print(f"{name:32s} {r2:6.3f} {rmse:15,.0f} {mape:9.1f}%")
