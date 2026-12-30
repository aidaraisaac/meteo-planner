import urllib.request
import pandas as pd

villes = {"bobo": (11.18, -4.29), "dori": (14.03, -0.03), "ouahigouya": (13.58, -2.42)}
tout = pd.read_csv("meteo_propre.csv", parse_dates=["date"])

for nom, (lat, lon) in villes.items():
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=PRECTOTCORR,RH2M,PS&community=AG"
           f"&latitude={lat}&longitude={lon}"
           "&start=19900101&end=20251231&format=CSV")
    fichier = f"meteo_{nom}.csv"
    urllib.request.urlretrieve(url, fichier)
    with open(fichier) as f:
        lignes = f.readlines()
    debut = next(i for i, l in enumerate(lignes) if "-END HEADER-" in l) + 1
    d = pd.read_csv(fichier, skiprows=debut).replace(-999, float("nan"))
    d["date"] = pd.to_datetime(d["YEAR"] * 1000 + d["DOY"], format="%Y%j")
    d = d[["date", "PRECTOTCORR", "RH2M", "PS"]]
    d.columns = ["date"] + [f"{c}_{nom}" for c in d.columns[1:]]
    tout = tout.merge(d, on="date")

tout.to_csv("meteo_villes.csv", index=False)
print(tout.shape)