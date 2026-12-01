import csv
import numpy as np

# 1. Load data
rows = list(csv.DictReader(open("Housing.csv")))

yes_no = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
numeric = ["area", "bedrooms", "bathrooms", "stories", "parking"]

# 2. Turn every column into numbers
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

# 3. Split: 80% to learn from, 20% to test on
rng = np.random.default_rng(42)
idx = rng.permutation(len(y))
cut = int(0.8 * len(y))
train, test = idx[:cut], idx[cut:]

# 4. Fit: find the m's and c (least squares)
A = np.column_stack([X[train], np.ones(len(train))])
coefs, *_ = np.linalg.lstsq(A, y[train], rcond=None)
m, c = coefs[:-1], coefs[-1]

# 5. Test on houses the model has never seen
pred = X[test] @ m + c
err = y[test] - pred
rmse = np.sqrt(np.mean(err ** 2))
r2 = 1 - np.sum(err ** 2) / np.sum((y[test] - y[test].mean()) ** 2)

print(f"Starting price (c): {c:,.0f}\n")
print("What each feature adds to the price:")
for name, val in sorted(zip(features, m), key=lambda t: -abs(t[1])):
    print(f"  {name:16s} {val:>+12,.0f}")
print(f"\nR2 on test houses:   {r2:.2f}")
print(f"Typical error (RMSE): {rmse:,.0f}")

print("\nSample predictions:")
for i in range(5):
    print(f"  actual {y[test][i]:>12,.0f}   predicted {pred[i]:>12,.0f}")

# 6. Predict a new house
new_house = {"area": 6000, "bedrooms": 3, "bathrooms": 2, "stories": 2, "parking": 1,
             "mainroad": 1, "guestroom": 0, "basement": 1, "hotwaterheating": 0,
             "airconditioning": 1, "prefarea": 1, "semi_furnished": 0, "unfurnished": 0}
x_new = np.array([new_house[f] for f in features])
print(f"\nNew house predicted price: {x_new @ m + c:,.0f}")
