import joblib

model = joblib.load("rf_model (2).pkl")
scaler = joblib.load("scaler.pkl")
print("Model aur scaler load ho gaye!")