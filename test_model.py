import joblib

model = joblib.load("house_price_model.pkl")

prediction = model.predict([[
    8.3,     # MedInc
    41,      # HouseAge
    6.9,     # AveRooms
    1.0,     # AveBedrms
    322,     # Population
    2.5,     # AveOccup
    37.88,   # Latitude
    -122.23  # Longitude
]])

print(prediction)