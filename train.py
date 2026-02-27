import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from utils import create_sequences, preprocess_data

os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("data.csv.csv")

feature_columns = ['Pressure', 'Wind_Speed', 'temp_min(c)','temp_max(c)', 'normalized_label']
scaled_data, scaler = preprocess_data(df, feature_columns)

X, y = create_sequences(scaled_data)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Build Model
model = Sequential()
model.add(LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(64))
model.add(Dropout(0.2))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

model.fit(X_train, y_train, epochs=1, batch_size=32, validation_data=(X_test, y_test))

model.save("models/lstm_weather.h5")

print("Model trained and saved successfully!")