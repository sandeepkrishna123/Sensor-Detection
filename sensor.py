import pandas as pd
import numpy as np
from datetime import datetime, timedelta

rng = np.random.default_rng(11)

total_points = 1000
base_time = datetime.now()
time_col = [base_time + timedelta(seconds=s) for s in range(total_points)]

wave = np.sin(np.linspace(0, 25, total_points)) * 8 + 48
random_disturbance = rng.normal(0, 1.8, total_points)

sensor_stream = wave + random_disturbance
gt = np.zeros(total_points)

anomaly_positions = rng.choice(total_points, size=50, replace=False)

for i in anomaly_positions:
    pattern = rng.integers(0, 3)

    if pattern == 0:
        sensor_stream[i] += rng.integers(22, 38)
    elif pattern == 1:
        sensor_stream[i] -= rng.integers(22, 38)
    else:
        sensor_stream[i] += rng.integers(-28, 28)

    gt[i] = 1

dataset = pd.DataFrame({
    "timestamp": time_col,
    "sensor_value": sensor_stream,
    "is_anomaly": gt
})

dataset.to_csv("sensor_data.csv", index=False)
print("sensor_data.csv created.")
