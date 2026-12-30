import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score

torch.manual_seed(42)
df = pd.read_csv("meteo_propre.csv", parse_dates=["date"])
df["pluie"] = np.log1p(df["PRECTOTCORR"])            # réduit l'effet des très grosses pluies
df["sin_jour"] = np.sin(2 * np.pi * df["DOY"] / 365.25)
df["cos_jour"] = np.cos(2 * np.pi * df["DOY"] / 365.25)
df["sin_vent"] = np.sin(np.radians(df["WD2M"]))
df["cos_vent"] = np.cos(np.radians(df["WD2M"]))
colonnes = ["pluie", "T2M", "RH2M", "PS", "WS2M", "sin_vent", "cos_vent", "sin_jour", "cos_jour"]

y = torch.tensor((df["PRECTOTCORR"].shift(-1) > 1).values, dtype=torch.float32)
annee, mois = df["date"].dt.year, df["date"].dt.month

# normalisation calculée sur le train seulement
base = df.loc[annee <= 2017, colonnes]
X = torch.tensor(((df[colonnes] - base.mean()) / base.std()).values, dtype=torch.float32)

train = [i for i in range(29, len(df)) if annee[i] <= 2017]
valid = [i for i in range(29, len(df)) if 2018 <= annee[i] <= 2020 and 5 <= mois[i] <= 10]

def sequences(indices):                               # 30 jours se terminant au jour i
    return torch.stack([X[i - 29 : i + 1] for i in indices])

X_train, y_train = sequences(train), y[train]
X_valid, y_valid = sequences(valid), y[valid]

class Modele(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(colonnes), 64, batch_first=True)
        self.sortie = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.sortie(out[:, -1]).squeeze(1)     # on lit le dernier jour

modele = Modele()
optimiseur = torch.optim.AdamW(modele.parameters(), lr=1e-3)
perte_fn = nn.BCEWithLogitsLoss()

for epoque in range(10):
    modele.train()
    for lot in torch.randperm(len(X_train)).split(64):
        perte = perte_fn(modele(X_train[lot]), y_train[lot])
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()

    modele.eval()
    with torch.no_grad():
        p = (torch.sigmoid(modele(X_valid)) > 0.5).int()
    print(f"époque {epoque + 1} : précision {precision_score(y_valid, p):.2f}, "
          f"rappel {recall_score(y_valid, p):.2f}, F1 {f1_score(y_valid, p):.3f}")