# Fraud Detection - DecisionTree

Projet de détection de fraude bancaire réalisé dans le cadre d'un TP de machine learning.
L'idée c'est de partir d'un dataset de transactions, faire une analyse complète, créer des features utiles et entraîner un arbre de décision en cherchant les meilleurs hyperparamètres.

---

## Ce que contient le projet

```
fraud-detection/
│
├── Fraud_Detection_Dataset.csv       # le dataset
├── fraud_detection_pipeline.py       # le script principal
├── eda_overview.png                  # graphiques EDA (générés en lançant le script)
├── model_results.png                 # résultats du modèle (générés en lançant le script)
└── README.md
```

---

## Le dataset

Le fichier `Fraud_Detection_Dataset.csv` contient environ 51 000 transactions bancaires avec les colonnes suivantes :

| Colonne | Description |
|---|---|
| `Transaction_ID` | identifiant unique (pas utile pour le modèle) |
| `User_ID` | identifiant utilisateur (pas utile non plus) |
| `Transaction_Amount` | montant en € |
| `Transaction_Type` | type de transaction (ATM, virement, etc.) |
| `Time_of_Transaction` | heure (0 à 23) |
| `Device_Used` | appareil (Mobile, Desktop, Tablet) |
| `Location` | ville |
| `Previous_Fraudulent_Transactions` | nb de fraudes déjà commises sur le compte |
| `Account_Age` | ancienneté du compte en jours |
| `Number_of_Transactions_Last_24H` | nb de transactions dans les dernières 24h |
| `Payment_Method` | moyen de paiement (CB, UPI, débit...) |
| `Fraudulent` | **la cible** : 0 = légitime, 1 = fraude |

Le dataset est pas du tout équilibré, les fraudes représentent une toute petite partie des transactions — c'est réaliste mais ça complique un peu les choses pour l'évaluation.

---

## Installation

Python 3.8 minimum. Les libs nécessaires :

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Lancer le script

```bash
python fraud_detection_pipeline.py
```

Le fichier CSV doit être dans le même dossier. Si c'est pas le cas, modifier la variable `DATASET_PATH` en haut du script.

---

## Ce que fait le script, étape par étape

### 1. Chargement

Rien de spécial, on charge le CSV avec pandas et on regarde à quoi ça ressemble.

---

### 2. EDA

Avant de toucher quoi que ce soit, j'ai voulu comprendre les données :

- vérifier les valeurs manquantes et leur proportion
- regarder combien il y a de fraudes vs transactions normales
- sortir les stats de base (moyenne, écart-type, etc.) sur les colonnes numériques
- lister les modalités des colonnes catégorielles

Tout ça génère un graphique `eda_overview.png` avec 9 plots :
- distribution de la cible
- histogrammes des montants et des heures par classe
- boxplots de l'âge du compte et du volume de transactions 24h
- taux de fraude selon le type de transaction, l'appareil et le moyen de paiement

---

### 3. Feature Engineering

#### Nettoyage d'abord

- suppression de `Transaction_ID` et `User_ID` (inutiles pour prédire)
- `"Unknown Device"` et `"Invalid Method"` traités comme des NaN (c'est clairement des données pourries)
- imputation par la **médiane** pour les colonnes numériques (plus robuste que la moyenne face aux valeurs extrêmes)
- imputation par la **mode** pour les colonnes catégorielles

#### Nouvelles features

J'ai créé 5 features supplémentaires qui me semblaient pertinentes :

| Feature | Ce que ça représente |
|---|---|
| `Time_Bucket` | tranche horaire : matin / après-midi / soir / nuit |
| `Amount_per_Tx_24H` | montant moyen ramené au volume de transactions sur 24h |
| `Is_New_Account` | 1 si le compte a moins de 30 jours |
| `Fraud_Rate_Account` | ratio fraudes passées / ancienneté du compte |
| `High_Amount` | 1 si le montant dépasse le 95e percentile |

---

### 4. Préparation

- **Label Encoding** sur toutes les variables catégorielles (y compris `Time_Bucket`)
- **Split 80/20 stratifié** — la stratification c'est important ici pour garder la même proportion de fraudes dans le train et le test
- **StandardScaler** pour normaliser les features (pas strictement nécessaire pour un arbre de décision, mais c'est une bonne habitude et ça permet de comparer plus facilement si on veut tester d'autres modèles après)

---

### 5. Modèle et hyperparamétrage

Modèle utilisé : `DecisionTreeClassifier` de scikit-learn.

Pour trouver les bons hyperparamètres, j'ai utilisé un `GridSearchCV` avec une validation croisée `StratifiedKFold` à 5 folds. La métrique choisie c'est le **F1-score** plutôt que l'accuracy, parce qu'avec un dataset déséquilibré l'accuracy peut être trompeuse (un modèle qui prédit "tout légitime" aurait quand même un bon score).

Grille testée :

| Hyperparamètre | Valeurs |
|---|---|
| `max_depth` | 5, 10, 15, 20, None |
| `min_samples_split` | 2, 10, 20 |
| `min_samples_leaf` | 1, 5, 10 |
| `criterion` | gini, entropy |
| `class_weight` | balanced, None |

Ça fait 180 combinaisons au total, chacune testée sur 5 folds — le `n_jobs=-1` permet d'utiliser tous les cores dispo pour que ce soit pas trop long.

---

### 6. Évaluation

Sur le jeu de test :
- rapport de classification complet (precision, recall, F1 par classe)
- ROC-AUC pour avoir une idée plus globale de la capacité de discrimination du modèle

---

### 7. Visualisations des résultats

Le script génère aussi `model_results.png` avec :
- la matrice de confusion
- la courbe ROC avec l'AUC
- l'importance des features (selon le critère de Gini)
- une heatmap des scores GridSearch selon `max_depth` et `min_samples_split`
- une visualisation de l'arbre (limitée à depth=3 pour rester lisible)

---

## Résumé affiché en fin d'exécution

```
============================================================
  RÉCAPITULATIF FINAL
============================================================
  Taux de fraude dans le dataset : X.XX%
  Taille train / test            : XX,XXX / X,XXX
  Features utilisées             : XX
  Meilleur F1 (Cross-Validation) : X.XXXX
  ROC-AUC (test set)             : X.XXXX
  Meilleurs hyperparamètres      :
    criterion                 = ...
    max_depth                 = ...
    min_samples_leaf          = ...
    min_samples_split         = ...
    class_weight              = ...
============================================================
```

---

## Quelques notes sur les choix faits

- J'ai choisi le F1 comme métrique principale à cause du déséquilibre des classes
- `class_weight="balanced"` dans la grille permet à l'arbre de tenir compte de ce déséquilibre directement, sans avoir à faire du sur-échantillonnage
- L'imputation médiane plutôt que moyenne pour éviter que les valeurs extrêmes faussent les imputations
- Le split stratifié c'est vraiment indispensable ici, sinon on risque d'avoir des folds sans (ou presque sans) fraudes
