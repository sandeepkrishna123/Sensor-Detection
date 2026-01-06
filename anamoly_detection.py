import pandas as pd
import numpy as np
import time
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

data = pd.read_csv("sensor_data.csv")

x = data["sensor_value"].values
truth = data["is_anomaly"].values

# ----------- Statistical (Z-Score) -----------

t1 = time.time()
avg = x.mean()
spread = x.std()

zs = (x - avg) / spread
limit = 3.0
stat_guess = (np.abs(zs) > limit).astype(int)
t_stat = time.time() - t1

# ----------- ML (Isolation Forest) -----------

t2 = time.time()
iso = IsolationForest(contamination=0.05, random_state=8)
iso.fit(x.reshape(-1,1))

ml_out = iso.predict(x.reshape(-1,1))
ml_out = np.where(ml_out == -1, 1, 0)
t_ml = time.time() - t2

# ----------- Evaluation -----------

def check(y, yhat):
    return (
        precision_score(y, yhat),
        recall_score(y, yhat),
        f1_score(y, yhat)
    )

sp, sr, sf = check(truth, stat_guess)
mp, mr, mf = check(truth, ml_out)

final = data.copy()
final["stat_method"] = stat_guess
final["ml_method"] = ml_out
final.to_csv("anomaly_results.csv", index=False)

summary = f"""
ANOMALY DETECTION SUMMARY

Total Records: {len(data)}

--- Z-SCORE METHOD ---
Precision : {sp:.4f}
Recall    : {sr:.4f}
F1 Score  : {sf:.4f}
Time Taken: {t_stat:.6f}s

--- ISOLATION FOREST ---
Precision : {mp:.4f}
Recall    : {mr:.4f}
F1 Score  : {mf:.4f}
Time Taken: {t_ml:.6f}s

"""

with open("comparison_report.txt", "w") as file:
    file.write(summary)

print("Completed.")
print(summary)
