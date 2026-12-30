import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv("meteo_villes.csv", parse_dates=["date"])
df["pluie_hier"] = df["PRECTOTCORR"].shift(1)
df["pluie_7j"] = df["PRECTOTCORR"].rolling(7).sum()
df["sin_jour"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
df["cos_jour"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
df["sin_vent"] = np.sin(np.radians(df["WD2M"]))
df["cos_vent"] = np.cos(np.radians(df["WD2M"]))
df["pluie_demain"] = df["PRECTOTCORR"].shift(-1)
df = df.dropna()

y = (df["pluie_demain"] > 1).astype(int)        # 1 = plus de 1 mm demain
colonnes = ["PRECTOTCORR", "pluie_hier", "pluie_7j", "T2M", "RH2M", "PS",
            "WS2M", "sin_vent", "cos_vent", "sin_jour", "cos_jour"]

train = df["date"].dt.year <= 2017
valid = df["date"].dt.year.between(2018, 2020) & df["date"].dt.month.between(5, 10)

modele = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42)
modele.fit(df.loc[train, colonnes], y[train])

previsions = {
    "Persistance": (df.loc[valid, "PRECTOTCORR"] > 1).astype(int),
    "Forêt": modele.predict(df.loc[valid, colonnes]),
}
for nom, p in previsions.items():
    print(f"{nom} : précision {precision_score(y[valid], p):.2f}, "
          f"rappel {recall_score(y[valid], p):.2f}, F1 {f1_score(y[valid], p):.2f}")

voisines = [c for c in df.columns if c.endswith(("_bobo", "_dori", "_ouahigouya"))]

for nom, cols in {"Ouaga seule": colonnes, "Avec voisines": colonnes + voisines}.items():
    modele.fit(df.loc[train, cols], y[train])
    p = modele.predict(df.loc[valid, cols])
    print(f"{nom} : précision {precision_score(y[valid], p):.2f}, "
          f"rappel {recall_score(y[valid], p):.2f}, F1 {f1_score(y[valid], p):.3f}")