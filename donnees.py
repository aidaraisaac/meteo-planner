import urllib.request
import pandas as pd
import matplotlib.pyplot as plt

url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
       "?parameters=T2M,PRECTOTCORR,RH2M,WS2M,PS,WD2M&community=AG"
       "&latitude=12.37&longitude=-1.52"
       "&start=19900101&end=20251231&format=CSV")
urllib.request.urlretrieve(url, "meteo.csv")

# le fichier commence par un en-tête explicatif : on le saute
with open("meteo.csv") as f:
    lignes = f.readlines()
debut = next(i for i, l in enumerate(lignes) if "-END HEADER-" in l) + 1

df = pd.read_csv("meteo.csv", skiprows=debut)
df["date"] = pd.to_datetime(df["YEAR"] * 1000 + df["DOY"], format="%Y%j")
df = df.replace(-999, float("nan"))      # -999 = valeur manquante

print(df.head())
print(df.shape)
print(df.isna().sum())

df.set_index("date")["T2M"].plot(figsize=(12, 4), title="Température moyenne")
plt.show()
df.to_csv("meteo_propre.csv", index=False)