import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("meteo_propre.csv", parse_dates=["date"])
df["T_hier"] = df["T2M"].shift(1)
df["T_7j"] = df["T2M"].rolling(7).mean()
df["sin_jour"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
df["cos_jour"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
df["sin_vent"] = np.sin(np.radians(df["WD2M"]))
df["cos_vent"] = np.cos(np.radians(df["WD2M"]))
df["demain"] = df["T2M"].shift(-1)
df = df.dropna()

train = df[df["date"].dt.year <= 2017]
valid = df[df["date"].dt.year.between(2018, 2020)]

base = ["T2M", "T_hier", "T_7j", "RH2M", "WS2M", "PRECTOTCORR", "sin_jour", "cos_jour"]
essais = {"sans": base, "avec": base + ["PS", "sin_vent", "cos_vent"]}

for nom, colonnes in essais.items():
    foret = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42)
    foret.fit(train[colonnes], train["demain"])
    erreur = (valid["demain"] - foret.predict(valid[colonnes])).abs().mean()
    print(f"{nom} les nouveaux indices : {erreur:.3f} °C")