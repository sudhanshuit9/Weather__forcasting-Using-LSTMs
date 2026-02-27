import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

def preprocess_data(df, feature_columns):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[feature_columns])
    joblib.dump(scaler, "models/scaler.save")
    return scaled_data, scaler

def create_sequences(data, time_steps=60):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i+time_steps])
        y.append(data[i+time_steps][0])  # predicting temperature
    return np.array(X), np.array(y)