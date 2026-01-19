from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
import pickle

app = FastAPI(title="Yield Prediction API")

# Chargement des artefacts au démarrage
models = {}
encoders = {}
loading_error = None

def load_artifacts():
    global models, encoders, loading_error
    try:
        # Chargement des encodeurs
        if os.path.exists("label_encoder_area.pkl"):
            with open("label_encoder_area.pkl", "rb") as f:
                encoders['area'] = pickle.load(f)
        else:
            raise FileNotFoundError("label_encoder_area.pkl manquant")

        if os.path.exists("label_encoder_item.pkl"):
            with open("label_encoder_item.pkl", "rb") as f:
                encoders['item'] = pickle.load(f)
        else:
            raise FileNotFoundError("label_encoder_item.pkl manquant")
            
        # Chargement des modèles
        if os.path.exists("random_forest_model.pkl"):
            with open("random_forest_model.pkl", "rb") as f:
                models['random_forest'] = pickle.load(f)
        else:
            raise FileNotFoundError("random_forest_model.pkl manquant")
        
        # XGBoost (optionnel si non installé ou fichier absent)
        if os.path.exists("xgboost_model.pkl"):
            try:
                with open("xgboost_model.pkl", "rb") as f:
                    models['xgboost'] = pickle.load(f)
            except Exception as e:
                print(f"Echec chargement XGBoost: {e}")
                
        print(f"Modèles chargés : {list(models.keys())}")
        
    except Exception as e:
        print(f"Erreur lors du chargement des modèles : {e}")
        loading_error = str(e)

# Appel au chargement
load_artifacts()

class PredictionInput(BaseModel):
    Country: str
    Crop: str
    Year: int
    Avg_Rainfall_mm: float
    Pesticides_Tonnes: float
    Avg_Temp: float
    Model_Type: str = "random_forest" # "random_forest" ou "xgboost"

@app.get("/")
def home():
    return {
        "message": "API de prédiction est en ligne.",
        "available_models": list(models.keys()),
        "loading_error": loading_error
    }

@app.post("/predict")
def predict(input_data: PredictionInput):
    model_name = input_data.Model_Type.lower()
    
    if model_name not in models:
        raise HTTPException(status_code=400, detail=f"Modèle '{model_name}' non trouvé. Disponibles: {list(models.keys())}")
    
    model = models[model_name]
    le_area = encoders['area']
    le_item = encoders['item']

    try:
        # Encodage des variables catégorielles
        # Note: input_data.Country doit exister dans l'encodeur, sinon erreur
        if input_data.Country not in le_area.classes_:
             raise HTTPException(status_code=400, detail=f"Pays '{input_data.Country}' inconnu du modèle.")
        if input_data.Crop not in le_item.classes_:
             raise HTTPException(status_code=400, detail=f"Culture '{input_data.Crop}' inconnue du modèle.")
             
        area_encoded = le_area.transform([input_data.Country])[0]
        item_encoded = le_item.transform([input_data.Crop])[0]
        
        # Préparation du vecteur de features
        # L'ordre doit correspondre à celui de l'entraînement.
        # Basé sur les fichiers fournis, on suppose : Year, rainfall, pesticides, temp, area, item
        # Ou l'ordre du CSV original : Area, Item, Year, rainfall, pesticides, temp
        # Essayons de construire un DataFrame avec des noms de colonnes explicites pour aider les modèles (surtout XGBoost/RF récents)
        
        features_dict = {
            'Year': [input_data.Year],
            'average_rain_fall_mm_per_year': [input_data.Avg_Rainfall_mm],
            'pesticides_tonnes': [input_data.Pesticides_Tonnes],
            'avg_temp': [input_data.Avg_Temp],
            'Area': [area_encoded],
            'Item': [item_encoded]
        }
        
        # On crée un DataFrame. L'ordre des colonnes est crucial si le modèle n'utilise pas les noms.
        # Ordre probable (numérique, catégoriel) ou (catégoriel, numérique).
        # TENTATIVE : Ordre correspondant à yield_df.csv (sauf target)
        # Area, Item, Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp
        
        cols_order = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Area', 'Item']
        
        # Si c'est XGBoost, il a souvent besoin d'un ordre spécifique ou identique à l'entrainement.
        # Si le modèle a l'attribut feature_names_in_, on l'utilise
        if hasattr(model, "feature_names_in_"):
             cols_order = model.feature_names_in_
        
        df = pd.DataFrame(features_dict)
        # Réorganisation selon l'ordre détecté ou par défaut
        # Si feature_names_in_ existe, on filtre/ordonne. Sinon on prend le risque de l'ordre par défaut.
        if hasattr(model, "feature_names_in_"):
            df = df[model.feature_names_in_]
        else:
            # Fallback ordre "intuitif" si pas d'info, ou ordre CSV
            # Ici on laisse l'ordre par défaut de features_dict (Year, Rain, Pest, Temp, Area, Item)
            # C'est un risque sans le code d'entrainement.
            pass

        prediction = model.predict(df)
        
        return {"predicted_yield": float(prediction[0]), "model_used": model_name}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")

