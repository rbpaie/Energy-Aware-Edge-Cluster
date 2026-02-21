import pandas as pd
from energy_model import EnergyModel

df = pd.read_csv("training_data.csv")
X = df[["cpu_util", "temp", "queue", "freq", "power"]]
y = df["energy"]

model = EnergyModel()
model.train(X, y)
print("trained model saved")
