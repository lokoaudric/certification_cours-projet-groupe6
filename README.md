# 🌾 Yield Prediction - Analyse et Prédiction des Rendements Agricoles Mondiaux

Projet complet de Data Science comprenant l'analyse exploratoire des données (EDA), la modélisation prédictive et le déploiement d'une API de prédiction des rendements agricoles.

## 📋 Description

Ce projet propose une solution end-to-end pour analyser les facteurs influençant les rendements agricoles mondiaux et développer des modèles prédictifs. Il comprend :

- **📊 Analyse Exploratoire (EDA)** : Notebook Jupyter complet avec visualisations et insights
- **🤖 Modélisation ML** : Random Forest et XGBoost pour la prédiction
- **🚀 API REST** (FastAPI) pour les prédictions en production
- **🖥️ Interface utilisateur** (Streamlit) pour interagir avec les modèles
- **🐳 Containerisation Docker** pour un déploiement simplifié
- **🔄 Mise à jour automatique** du dataset depuis Kaggle

## 🏗️ Architecture du Projet

```
production/
│
├── 📊 ANALYSE & EDA
│   └── data_preparation.ipynb    # Notebook EDA complet (~3300 lignes)
│
├── 📁 DONNÉES SOURCES
│   ├── yield_df.csv              # Dataset fusionné principal (~28,000 obs)
│   ├── yield.csv                 # Rendements agricoles FAO (~56,000 obs)
│   ├── pesticides.csv            # Utilisation pesticides (~4,300 obs)
│   ├── rainfall.csv              # Précipitations annuelles
│   └── temp.csv                  # Températures moyennes
│
├── 🤖 MODÈLES ML
│   ├── train.py                  # Script d'entraînement (pipeline sklearn)
│   ├── regenerate_models.py      # Régénération des modèles RF et XGBoost
│   ├── random_forest_model.pkl   # Modèle Random Forest entraîné
│   ├── xgboost_model.pkl         # Modèle XGBoost entraîné
│   ├── model.joblib              # Modèle pipeline complet
│   ├── label_encoder_area.pkl    # Encodeur pour les pays
│   └── label_encoder_item.pkl    # Encodeur pour les cultures
│
├── 🚀 DÉPLOIEMENT
│   ├── api.py                    # API FastAPI de prédiction
│   ├── streamlit_app.py          # Interface utilisateur Streamlit
│   ├── Dockerfile                # Configuration Docker
│   ├── entrypoint.sh             # Script d'entrée Docker
│   └── update_dataset.py         # Mise à jour auto depuis Kaggle
│
└── ⚙️ CONFIGURATION
    ├── requirements.txt          # Dépendances Python
    ├── .env                      # Variables d'environnement
    └── .gitignore                # Fichiers ignorés par Git
```

## 📊 Analyse Exploratoire des Données (EDA)

Le notebook `data_preparation.ipynb` contient une analyse approfondie des données agricoles mondiales :

### 📥 Partie 1 : Chargement et Exploration Initiale
- Chargement des datasets (yield, pesticides, rainfall, temp)
- Analyse des valeurs manquantes
- Structure et types de données
- Segmentation géographique (Afrique vs Monde)

### 🔍 Partie 2 : Analyse Univariée et Bivariée
- Distribution des rendements par culture et par pays
- Évolution temporelle (1990-2016)
- Analyse des pesticides : Top 10 pays utilisateurs
- Corrélation entre variables environnementales et rendements

### 📈 Partie 3 : Visualisations Avancées
- Heatmaps de corrélation
- Boxplots par décennie et par région
- Évolution moyenne des facteurs environnementaux
- Comparaisons régionales (Afrique vs reste du monde)

### 🤖 Partie 4 : Modélisation et Prédictions
- Entraînement Random Forest et XGBoost
- Évaluation des performances (R², RMSE)
- Importance des features
- Prédictions pour 2025-2027

### Lancer le notebook

```bash
jupyter notebook data_preparation.ipynb
```

## 📁 Sources des Données

Les données proviennent de la **FAO (Organisation des Nations Unies pour l'alimentation et l'agriculture)** :

| Fichier | Description | Observations |
|---------|-------------|--------------|
| `yield_df.csv` | Dataset fusionné principal | ~28,000 |
| `yield.csv` | Rendements agricoles détaillés | ~56,700 |
| `pesticides.csv` | Utilisation des pesticides par pays | ~4,350 |
| `rainfall.csv` | Précipitations annuelles | Variable |
| `temp.csv` | Températures moyennes | Variable |

**Période couverte** : 1990-2016 (variable selon les fichiers)
**Couverture** : Plus de 100 pays

## 🚀 Installation

### Prérequis

- Python 3.9+
- Docker (optionnel, recommandé)
- Compte Kaggle avec clés API (pour la mise à jour automatique)

### Installation locale

```bash
# 1. Cloner le repository
git clone <repository-url>
cd production

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Régénérer les modèles (si nécessaire)
python regenerate_models.py
```

## 🐳 Utilisation avec Docker

### Construction et lancement

```bash
# Construction de l'image
docker build -t yield-prediction .

# Lancement simple
docker run -p 8000:8000 yield-prediction

# Avec réentraînement forcé
docker run -p 8000:8000 -e FORCE_RETRAIN=true yield-prediction

# Avec mise à jour automatique Kaggle
docker run -p 8000:8000 \
  -e AUTO_UPDATE_DATASET=true \
  -e KAGGLE_USERNAME=votre_username \
  -e KAGGLE_KEY=votre_cle_api \
  yield-prediction
```

### Variables d'environnement

| Variable | Description | Valeur par défaut |
|----------|-------------|-------------------|
| `FORCE_RETRAIN` | Force le réentraînement des modèles | `false` |
| `AUTO_UPDATE_DATASET` | Active la mise à jour auto depuis Kaggle | `false` |
| `KAGGLE_USERNAME` | Nom d'utilisateur Kaggle | - |
| `KAGGLE_KEY` | Clé API Kaggle | - |

## 📡 API REST

### Démarrage

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

#### `GET /` - Statut de l'API

```json
{
  "message": "API de prédiction est en ligne.",
  "available_models": ["random_forest", "xgboost"],
  "loading_error": null
}
```

#### `POST /predict` - Prédiction de rendement

**Requête :**
```json
{
  "Country": "France",
  "Crop": "Wheat",
  "Year": 2025,
  "Avg_Rainfall_mm": 800.0,
  "Pesticides_Tonnes": 50.0,
  "Avg_Temp": 15.5,
  "Model_Type": "random_forest"
}
```

**Réponse :**
```json
{
  "predicted_yield": 45678.90,
  "model_used": "random_forest"
}
```

### Paramètres de prédiction

| Paramètre | Type | Description |
|-----------|------|-------------|
| `Country` | string | Pays de production |
| `Crop` | string | Culture (Maize, Wheat, Potatoes, etc.) |
| `Year` | int | Année de prédiction |
| `Avg_Rainfall_mm` | float | Pluviométrie moyenne (mm/an) |
| `Pesticides_Tonnes` | float | Quantité de pesticides (tonnes) |
| `Avg_Temp` | float | Température moyenne (°C) |
| `Model_Type` | string | `random_forest` ou `xgboost` |

## 🖥️ Interface Streamlit

```bash
streamlit run streamlit_app.py
```

Accessible à : `http://localhost:8501`

**Fonctionnalités :**
- Sélection du pays et de la culture via listes déroulantes
- Saisie des paramètres environnementaux
- Choix du modèle de prédiction
- Affichage du rendement prédit en hg/ha

> ⚠️ L'interface nécessite que l'API soit en cours d'exécution sur le port 8000.

## 🤖 Modèles de Machine Learning

### Random Forest Regressor
- **Algorithme** : Ensemble de 100 arbres de décision
- **Avantages** : Robuste aux outliers, interprétable via importance des features
- **Fichier** : `random_forest_model.pkl`

### XGBoost Regressor
- **Algorithme** : Gradient Boosting optimisé
- **Paramètres** : `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`
- **Avantages** : Haute performance, capture des relations non-linéaires
- **Fichier** : `xgboost_model.pkl`

### Features utilisées

| Feature | Description |
|---------|-------------|
| `Year` | Année |
| `average_rain_fall_mm_per_year` | Pluviométrie annuelle (mm) |
| `pesticides_tonnes` | Quantité de pesticides (tonnes) |
| `avg_temp` | Température moyenne (°C) |
| `Area` | Pays (encodé via LabelEncoder) |
| `Item` | Culture (encodé via LabelEncoder) |

## 📝 Exemples d'utilisation

### Via cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Country": "Kenya",
    "Crop": "Maize",
    "Year": 2025,
    "Avg_Rainfall_mm": 630,
    "Pesticides_Tonnes": 500,
    "Avg_Temp": 24,
    "Model_Type": "random_forest"
  }'
```

### Via Python

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "Country": "Algeria",
        "Crop": "Wheat",
        "Year": 2026,
        "Avg_Rainfall_mm": 89.0,
        "Pesticides_Tonnes": 1000,
        "Avg_Temp": 22.0,
        "Model_Type": "xgboost"
    }
)

print(response.json())
# {'predicted_yield': 12345.67, 'model_used': 'xgboost'}
```

## 🛠️ Dépendances principales

| Package | Utilisation |
|---------|-------------|
| pandas | Manipulation de données |
| scikit-learn | Modèles ML et prétraitement |
| xgboost | Modèle XGBoost |
| matplotlib / seaborn | Visualisations (EDA) |
| fastapi | Framework API REST |
| uvicorn | Serveur ASGI |
| streamlit | Interface utilisateur web |
| kaggle | API Kaggle pour mise à jour du dataset |

## 📄 Licence

Ce projet est développé dans le cadre d'un cours.

---

📧 Pour toute question ou suggestion, n'hésitez pas à ouvrir une issue.
