import pandas as pd

df = pd.read_csv("meteo_propre.csv", parse_dates=["date"])
df["demain"] = df["T2M"].shift(-1)          # la température du jour suivant
df = df.dropna(subset=["demain"])

train = df[df["date"].dt.year <= 2020]      # pour apprendre
test = df[df["date"].dt.year >= 2021]       # pour évaluer

# Méthode 1 : demain = aujourd'hui
erreur1 = (test["demain"] - test["T2M"]).abs().mean()

# Méthode 2 : demain = moyenne habituelle de ce jour de l'année
moyennes = train.groupby("DOY")["T2M"].mean()
jour_demain = (test["date"] + pd.Timedelta(days=1)).dt.dayofyear
erreur2 = (test["demain"] - jour_demain.map(moyennes)).abs().mean()

print(f"Persistance   : {erreur1:.2f} °C d'erreur moyenne")
print(f"Climatologie  : {erreur2:.2f} °C d'erreur moyenne")