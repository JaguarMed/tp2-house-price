import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
np.random.seed(42)

n_samples = 1000

square_feet = np.random.randint(500, 4000, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = np.random.randint(1, 4, n_samples)
age_years = np.random.randint(0, 80, n_samples)
lot_size = np.random.uniform(100.0, 1000.0, n_samples)
garage_spaces = np.random.randint(0, 3, n_samples)
neighborhood_score = np.random.uniform(1.0, 10.0, n_samples)

base_price = 50000
noise = np.random.normal(0, 20000, n_samples)

price = (
    base_price
    + square_feet * 150
    + bedrooms * 20000
    + bathrooms * 15000
    - age_years * 2000
    + lot_size * 10
    + garage_spaces * 5000
    + neighborhood_score * 5000
    + noise
)
df = pd.DataFrame({
    "square_feet": square_feet,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age_years,
    "lot_size": lot_size,
    "garage_spaces": garage_spaces,
    "neighborhood_score": neighborhood_score,
    "price": price
})

features = ["square_feet", "bedrooms", "bathrooms", "age_years",
            "lot_size", "garage_spaces", "neighborhood_score"]

X = df[features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42
)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("R² :", r2)

with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(features, f)

print("Fichiers sauvegardés : model.pkl, scaler.pkl, feature_names.pkl")
