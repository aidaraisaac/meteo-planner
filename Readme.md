# Prévision météo à Ouagadougou

Prévoir, à partir de données quotidiennes, **la température du lendemain** et **s'il pleuvra le lendemain** à Ouagadougou. Le projet compare des méthodes simples, une forêt aléatoire et un réseau LSTM, puis propose une application Streamlit.

**Auteur :** BANDE Aïdara Isaac, Master 2 IA et Science des données, École Polytechnique de Ouagadougou

## Résultats principaux

| Tâche (test 2021-2025) | Référence (persistance) | Forêt aléatoire |
|---|---|---|
| Température du lendemain, erreur moyenne | 0,76 °C | **0,68 °C** |
| Pluie du lendemain, F1 (mai à octobre) | 0,785 | **0,818** |

## Données

- Source : [NASA POWER](https://power.larc.nasa.gov/), données quotidiennes de 1990 à 2025 (13 149 jours).
- Point : latitude 12,37, longitude -1,52.
- Variables : température (`T2M`), pluie (`PRECTOTCORR`), humidité (`RH2M`), vent (`WS2M`, `WD2M`), pression (`PS`).
- Ce sont des **estimations** issues de satellites et de modèles, pas des mesures d'une station.

## Exploration

- Mois le plus chaud : avril (32,4 °C en moyenne) ; les plus frais : janvier et décembre (environ 23 °C).
- Pluies surtout de mai à octobre, avec un pic en août (239 mm en moyenne).
- Aucune tendance nette de la température annuelle sur ces données (entre 26,9 et 28,6 °C).

## Méthode

- Découpage **chronologique**, sans mélange.
- Choix des indices sur une période de validation (2018-2020).
- Comparaison systématique à des références simples : **persistance** (demain = aujourd'hui) et, pour la température, **climatologie** (moyenne habituelle de la date).
- Une pluie correspond à **plus de 1 mm** dans la journée.

## Température du lendemain

| Méthode | Erreur moyenne (test) |
|---|---|
| Climatologie | 1,30 °C |
| Persistance | 0,76 °C |
| Régression linéaire | 0,73 °C |
| **Forêt aléatoire** | **0,68 °C** |

- La température du jour est de loin l'indice le plus important.
- Pression et direction du vent apportent un petit gain en validation (0,718 → 0,700 °C).
- Le gain sur la persistance est le plus net en août et septembre, et presque nul en mars.
- Mai est le mois le plus difficile (erreur de 1,00 °C).

## Pluie du lendemain

Validation (mai à octobre, 2018-2020) :

| Méthode | Précision | Rappel | F1 |
|---|---|---|---|
| Persistance | 0,81 | 0,81 | 0,81 |
| Forêt (Ouagadougou seule) | 0,75 | 0,93 | 0,833 |
| Forêt + Bobo-Dioulasso, Dori, Ouahigouya | 0,76 | 0,92 | 0,831 |
| LSTM sur 30 jours (meilleure époque) | 0,76 | 0,92 | 0,831 |

Test final (mai à octobre, 2021-2025) :

| Méthode | Précision | Rappel | F1 |
|---|---|---|---|
| Persistance | 0,78 | 0,79 | 0,785 |
| **Forêt** | 0,75 | **0,89** | **0,818** |

**Ce qu'on en retient**

- La forêt détecte davantage de jours de pluie, au prix d'un peu plus de fausses alertes.
- Les villes voisines et le LSTM n'apportent pas de gain. Une hypothèse est que la limite vient des données journalières plus que du modèle.
- La forêt est retenue : à performance égale, elle est plus simple et plus rapide.

## Limites

- Données estimées, sur une grille large : les averses locales peuvent être mal représentées.
- Prévision à un jour seulement.
- La pluie n'est évaluée que de mai à octobre.
- La période 2021-2025 de la température avait déjà été consultée avant l'ajout des derniers indices.
- L'époque du LSTM a été choisie sur la validation, ce qui l'avantage légèrement.
- Le score affiché par l'application n'a pas été calibré : ce n'est pas une probabilité fiable.

## Installation et utilisation

```bash
pip install pandas matplotlib scikit-learn torch streamlit joblib
```

```bash
python donnees.py       # télécharge les données (fermer le graphique)
python explorer.py      # saisons et évolution annuelle
python reference.py     # persistance et climatologie
python validation.py    # choix des indices
python modele.py        # température : modèles et analyse des erreurs
python villes.py        # ajoute les villes voisines
python pluie.py         # pluie : validation
python lstm.py          # pluie : LSTM
python final.py         # test final, sauvegarde modele_pluie.joblib
streamlit run app.py    # application
```

L'application permet de choisir un jour, affiche le score de pluie pour le lendemain et le compare à ce qui s'est passé quand la donnée existe.

## Pistes d'amélioration

- données horaires ou mesures de stations locales ;
- images satellites des nuages ;
- calibration du score de pluie ;
- prévision à plusieurs jours.