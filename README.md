# House Price Prediction

Predicting house prices from features such as area, bathrooms, air conditioning and location, using linear regression and Random Forest.

## Dataset

`Housing.csv` contains 545 sold houses, each with a price and 12 features:

- **Size:** area (sq ft), bedrooms, bathrooms, stories, parking
- **Yes/No:** main road, guest room, basement, hot water heating, air conditioning, preferred area
- **Furnishing:** furnished, semi-furnished, unfurnished

Prices range from 1.75M to 13.3M (median 4.34M). There are no missing values or duplicates.

## Files

| File | What it does |
|---|---|
| `linear_regression.py` | Basic linear regression with an 80/20 train/test split, plus a prediction for a new house |
| `improve.py` | Tests log(price) and outlier removal using 5-fold cross-validation |
| `random_forest.py` | Compares Random Forest with linear regression and shows feature importance |

## Results (5-fold cross-validation)

| Model | R² | Typical error (RMSE) | Avg % off |
|---|---|---|---|
| **Linear regression + log(price)** | **0.666** | **1,080,000** | **16.8%** |
| Random Forest | 0.639 | 1,122,000 | 17.7% |
| Random Forest + log(price) | 0.633 | 1,133,000 | 17.0% |

## Key findings

- **Area and bathrooms** drive price the most. Air conditioning, stories and preferred area follow.
- **Unfurnished** houses sell for less than furnished ones.
- **Linear regression beat Random Forest.** The dataset is small and the relationships are mostly straight-line.
- **Data, not the model, limits accuracy.** Location, house age and condition aren't in the data.

## How to run

```bash
pip install -r requirements.txt
python linear_regression.py
python improve.py
python random_forest.py
```
