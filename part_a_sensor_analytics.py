import numpy as np
import os

np.random.seed(1313)

temperature = np.random.uniform(15, 45, (50, 24))
humidity    = np.random.uniform(20, 95, (50, 24))
battery     = np.random.uniform(10, 100, (50, 24))

data = np.stack([temperature, humidity, battery], axis=2)

print(f"Task 1 - Dataset shape: {data.shape}")

alert_mask    = (data[:, :, 0] > 40) | (data[:, :, 1] > 90)
alert_sensors = np.where(alert_mask.any(axis=1))[0]
print(f"Task 2 - Alert sensors: {alert_sensors.tolist()}")

daily_avg = data.mean(axis=1)
print(f"Task 3 - Daily averages shape: {daily_avg.shape}")

hourly_temp_avg = data[:, :, 0].mean(axis=0)
hottest_hour    = hourly_temp_avg.argmax()
print(f"Task 4 - Hottest hour: {hottest_hour} ({hottest_hour}:00), avg temp: {hourly_temp_avg[hottest_hour]:.2f}C")

battery_drop     = data[:, 0, 2] - data[:, -1, 2]
critical_battery = np.where(battery_drop > 50)[0]
print(f"Task 5 - Sensors with critical battery drain (>50%): {critical_battery.tolist()}")

metric_min = data.min(axis=(0, 1))
metric_max = data.max(axis=(0, 1))
normalized = (data - metric_min) / (metric_max - metric_min)
print(f"Task 6 - Normalized range: min={normalized.min():.4f}, max={normalized.max():.4f}")

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path   = os.path.join(script_dir, "sensor_summary.csv")

np.savetxt(
    csv_path,
    daily_avg,
    delimiter=",",
    fmt="%.4f",
    header="temperature,humidity,battery",
    comments=""
)

if os.path.exists(csv_path):
    print(f"Task 7 - sensor_summary.csv saved successfully!")
    print(f"         Location : {csv_path}")
    print(f"         Size     : {os.path.getsize(csv_path)} bytes")
    print(f"         Rows     : {daily_avg.shape[0]}  |  Columns: {daily_avg.shape[1]}")
else:
    print("Task 7 - ERROR: File was not saved. Check folder write permissions.")
