import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("meteo_propre.csv", parse_dates=["date"])

# ---------- les indices (features) ----------
df["T_hier"] = df["T2M"].shift(1)
df["T_7j"] = df["T2M"].rolling(7).mean()          # moyenne des 7 derniers jours
df["sin_jour"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
df["cos_jour"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
df["sin_vent"] = np.sin(np.radians(df["WD2M"]))
df["cos_vent"] = np.cos(np.radians(df["WD2M"]))
df["demain"] = df["T2M"].shift(-1)                # ce qu'on veut prédire
df = df.dropna()

colonnes = ["T2M", "T_hier", "T_7j", "RH2M", "WS2M", "PRECTOTCORR",
            "sin_jour", "cos_jour", "PS", "sin_vent", "cos_vent"]
train = df[df["date"].dt.year <= 2020]
test = df[df["date"].dt.year >= 2021]

modeles = {
    "Régression linéaire": LinearRegression(),
    "Forêt aléatoire": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
}

for nom, modele in modeles.items():
    modele.fit(train[colonnes], train["demain"])            # apprendre
    prevision = modele.predict(test[colonnes])              # prédire
    erreur = (test["demain"] - prevision).abs().mean()
    print(f"{nom} : {erreur:.2f} °C")

"""
Les features sont les informations données au modèle. shift(1) donne la température d'hier.
sin et cos indiquent le moment de l'année en tenant compte du fait que le 31 décembre est voisin du 1er janvier.
La régression linéaire additionne les indices, chacun avec un poids.
La forêt aléatoire fait la moyenne de nombreux arbres de décision.
"""

from sklearn.inspection import permutation_importance

foret = modeles["Forêt aléatoire"]
resultat = permutation_importance(
    foret, test[colonnes], test["demain"],
    scoring="neg_mean_absolute_error", n_repeats=5, random_state=42,
)

importances = pd.Series(resultat.importances_mean, index=colonnes)
print(importances.sort_values(ascending=False).round(3))

test = test.copy()
test["foret"] = (test["demain"] - foret.predict(test[colonnes])).abs()
test["persistance"] = (test["demain"] - test["T2M"]).abs()

print(test.groupby(test["date"].dt.month)[["persistance", "foret"]].mean().round(2))