import io, urllib.request
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd
import streamlit as st

modele, colonnes = joblib.load("modele_pluie.joblib")

@st.cache_data
def telecharger(debut, fin):
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=T2M,PRECTOTCORR,RH2M,WS2M,PS,WD2M&community=AG"
           "&latitude=12.37&longitude=-1.52"
           f"&start={debut:%Y%m%d}&end={fin:%Y%m%d}&format=CSV")
    texte = urllib.request.urlopen(url).read().decode()
    df = pd.read_csv(io.StringIO(texte.split("-END HEADER-")[1].strip()))
    df["date"] = pd.to_datetime(df["YEAR"] * 1000 + df["DOY"], format="%Y%j")
    return df.replace(-999, np.nan).dropna()

st.title("Pluie à Ouagadougou : le lendemain")
jour = st.date_input("Jour observé", value=date(2025, 8, 15), max_value=date.today())

df = telecharger(jour - timedelta(days=60), jour)
df["pluie_hier"] = df["PRECTOTCORR"].shift(1)
df["pluie_7j"] = df["PRECTOTCORR"].rolling(7).sum()
df["sin_jour"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
df["cos_jour"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
df["sin_vent"] = np.sin(np.radians(df["WD2M"]))
df["cos_vent"] = np.cos(np.radians(df["WD2M"]))
df = df.dropna()

derniere = df.iloc[[-1]]
proba = modele.predict_proba(derniere[colonnes])[0, 1]

st.write(f"Dernières données disponibles : **{derniere['date'].iloc[0]:%d/%m/%Y}**")
st.metric("Score de pluie pour le jour suivant", f"{proba:.0%}")
st.write("Pluie probable" if proba >= 0.5 else "Plutôt sec")
st.line_chart(df.set_index("date")["PRECTOTCORR"])
st.caption("Données NASA POWER (estimations). Modèle évalué de mai à octobre seulement.")

lendemain = derniere["date"].iloc[0].date() + timedelta(days=1)

if lendemain <= date.today():
    suite = telecharger(lendemain, lendemain)
    if not suite.empty:
        mm = suite["PRECTOTCORR"].iloc[0]
        st.write(f"Ce qui s'est passé le lendemain : **{mm:.1f} mm** "
                 f"({'pluie' if mm > 1 else 'sec'})")