import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("meteo_propre.csv", parse_dates=["date"])
df["mois"] = df["date"].dt.month
df["annee"] = df["date"].dt.year

# température moyenne par mois
temp_mois = df.groupby("mois")["T2M"].mean()

# pluie : total de chaque mois, puis moyenne sur les années
pluie_mois = df.groupby(["annee", "mois"])["PRECTOTCORR"].sum().groupby("mois").mean()

temp_an = df.groupby("annee")["T2M"].mean()

print(temp_mois.round(1))
print(pluie_mois.round(0))

fig, axes = plt.subplots(3, 1, figsize=(10, 10))
temp_mois.plot.bar(ax=axes[0], title="Température moyenne par mois (°C)")
pluie_mois.plot.bar(ax=axes[1], title="Pluie moyenne par mois (mm)")
temp_an.plot(ax=axes[2], title="Température moyenne par année (°C)")
plt.tight_layout()
plt.show()