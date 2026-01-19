import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

# Chemins relatifs vers les données
# Par défaut ".", pour fonctionner dans le conteneur Docker où le fichier est copié
DATA_DIR = os.getenv("DATA_DIR", ".")

def load_and_prep_data():
    print("Chargement des données...")
    # Chargement direct de yield_df.csv
    # Fallback vers ../archive si non trouvé (pour le dev local)
    path = os.path.join(DATA_DIR, 'yield_df.csv')
    if not os.path.exists(path):
         path = os.path.join("../archive", 'yield_df.csv')
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Le fichier de données n'a pas été trouvé : {path}")

    df = pd.read_csv(path)
    
    # Renommage des colonnes pour correspondre au format attendu par la suite du script
    # Colonnes dans yield_df.csv: 
    # Unnamed: 0, Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp
    
    df = df.rename(columns={
        'Area': 'Country',
        'Item': 'Crop',
        'hg/ha_yield': 'Yield_hg_ha',
        'average_rain_fall_mm_per_year': 'Avg_Rainfall_mm',
        'pesticides_tonnes': 'Pesticides_Tonnes',
        'avg_temp': 'Avg_Temp'
    })
    
    # Suppression de la colonne d'index si elle existe (souvent "Unnamed: 0")
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # Nettoyage final (suppression des NAs si nécessaire - bien que yield_df devrait être propre)
    df.dropna(inplace=True)
    
    return df

def train():
    df = load_and_prep_data()
    
    # Définition des features (X) et cible (y)
    # On exclut 'Year' de l'entrainement si on veut prédire sur des conditions futures sans dépendance temporelle explicite, 
    # ou on le garde. Ici on le garde comme feature.
    X = df[['Country', 'Crop', 'Year', 'Avg_Rainfall_mm', 'Pesticides_Tonnes', 'Avg_Temp']]
    y = df['Yield_hg_ha']

    # Pipeline de prétraitement
    categorical_features = ['Country', 'Crop']
    numeric_features = ['Year', 'Avg_Rainfall_mm', 'Pesticides_Tonnes', 'Avg_Temp']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numeric_features)
        ]
    )

    # Pipeline complet
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=10, random_state=42)) # n_estimators bas pour la rapidité exemple
    ])

    print("Entraînement du modèle...")
    model.fit(X, y)
    print("Modèle entraîné.")

    # Sauvegarde
    joblib.dump(model, 'model.joblib')
    print("Modèle sauvegardé sous 'model.joblib'")

if __name__ == "__main__":
    train()
