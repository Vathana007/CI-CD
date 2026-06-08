from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
housing = fetch_california_housing()

X = housing.data
y = housing.target

# Train model
model = RandomForestRegressor(n_estimators=10, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "house_price_model.pkl")

print("Model saved!")