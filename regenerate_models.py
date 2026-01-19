import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import xgboost as xgb
import os

def regenerate():
    print("Chargement des données pour régénération...")
    # Chargement
    if os.path.exists("yield_df.csv"):
        df = pd.read_csv("yield_df.csv")
    else:
        df = pd.read_csv("../archive/yield_df.csv")

    # Nettoyage colonnes inutiles
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # Renommage si nécessaire pour uniformiser
    # Basé sur yield_df.csv vu précédemment
    # Colonnes: Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp
    
    # 1. Encodage
    le_area = LabelEncoder()
    le_item = LabelEncoder()
    
    df['Area'] = le_area.fit_transform(df['Area'])
    df['Item'] = le_item.fit_transform(df['Item'])
    
    # Sauvegarde des encodeurs
    print("Sauvegarde des encodeurs...")
    with open("label_encoder_area.pkl", "wb") as f:
        pickle.dump(le_area, f)
    with open("label_encoder_item.pkl", "wb") as f:
        pickle.dump(le_item, f)
        
    # 2. Préparation Features / Target
    # Ordre features : Year, Rainfall, Pesticides, Temp, Area, Item
    X = df[['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Area', 'Item']]
    y = df['hg/ha_yield']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Random Forest
    print("Entraînement Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    with open("random_forest_model.pkl", "wb") as f:
        pickle.dump(rf, f)
        
    # 4. XGBoost
    print("Entraînement XGBoost...")
    xg_reg = xgb.XGBRegressor(objective ='reg:squarederror', n_estimators=100, seed=42)
    xg_reg.fit(X_train, y_train)
    
    with open("xgboost_model.pkl", "wb") as f:
        pickle.dump(xg_reg, f)
        
    print("Tous les modèles ont été régénérés avec succès.")

if __name__ == "__main__":
    regenerate()
