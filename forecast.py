import joblib
import numpy as np
from tensorflow.keras.models import load_model


def forecast_next_days(data, days=7):
    model = load_model("models/lstm_weather.h5", compile=False)
    scaler = joblib.load("models/scaler.save")

    predictions = []
    current_batch = data[-60:]

    for _ in range(days):
        pred = model.predict(current_batch.reshape(1, 60, data.shape[1]))[0][0]
        predictions.append(pred)

        new_row = np.append(pred, current_batch[-1][1:])
        current_batch = np.vstack((current_batch[1:], new_row))

    predictions = scaler.inverse_transform(
        np.column_stack([predictions, np.zeros((days, data.shape[1]-1))])
    )[:,0]

    return predictions