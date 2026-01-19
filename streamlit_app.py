import streamlit as st
import requests
import pandas as pd

# Configuration de la page
st.set_page_config(page_title="Prédiction de Rendement Agricole", layout="centered")

st.title("🌾 Prédiction de Rendement Agricole")
st.markdown("Cette application interroge votre API pour prédire le rendement des cultures.")

# Chargement des données pour alimenter les listes déroulantes
# On utilise le fichier CSV local pour connaître les Pays et Cultures disponibles
@st.cache_data
def load_options():
    try:
        df = pd.read_csv("yield_df.csv")
        # Colonnes attendues : Area (Pays), Item (Culture)
        if 'Area' in df.columns and 'Item' in df.columns:
            countries = sorted(df['Area'].unique().tolist())
            crops = sorted(df['Item'].unique().tolist())
            return countries, crops
        else:
            return [], []
    except Exception as e:
        st.warning(f"Impossible de charger les options depuis le CSV : {e}")
        return [], []

countries, crops = load_options()

# Si le chargement échoue, on met des valeurs par défaut pour tester
if not countries:
    countries = ["Albania", "Angola", "Argentina"]
if not crops:
    crops = ["Maize", "Potatoes", "Rice, paddy", "Sorghum", "Soybeans", "Wheat"]

# Formulaire de saisie
with st.form("prediction_form"):
    st.subheader("Paramètres de la culture")
    col1, col2 = st.columns(2)
    
    with col1:
        country = st.selectbox("Pays", countries)
        year = st.number_input("Année", min_value=1900, max_value=2100, value=2025, step=1)
        rainfall = st.number_input("Pluviométrie (mm/an)", min_value=0.0, value=1000.0, step=10.0)

    with col2:
        crop = st.selectbox("Culture", crops)
        pesticides = st.number_input("Pesticides (Tonnes)", min_value=0.0, value=100.0, step=10.0)
        temp = st.number_input("Température moyenne (°C)", value=20.0, step=0.1)
        
    model_choice = st.selectbox("Choisir le modèle", ["random_forest", "xgboost"])

    submitted = st.form_submit_button("Lancer la prédiction")

if submitted:
    # URL de l'API (localhost si lancé en local ou via Docker avec port mapping)
    api_url = "http://localhost:8000/predict"
    
    payload = {
        "Country": country,
        "Crop": crop,
        "Year": year,
        "Avg_Rainfall_mm": rainfall,
        "Pesticides_Tonnes": pesticides,
        "Avg_Temp": temp,
        "Model_Type": model_choice
    }

    st.write("---")
    st.info(f"Envoi de la requête à l'API (Modèle : {model_choice})...")
    
    try:
        response = requests.post(api_url, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            prediction = result.get('predicted_yield', 0)
            
            st.success("✅ Prédiction réussie !")
            st.metric(label="Rendement Estimé (hg/ha)", value=f"{prediction:,.2f}")
        else:
            st.error(f"Erreur de l'API : {response.status_code}")
            st.json(response.json())
            
    except requests.exceptions.ConnectionError:
        st.error("❌ Impossible de se connecter à l'API.")
        st.warning("Assurez-vous que votre conteneur Docker tourne (port 8000 exposé) ou que `api.py` est lancé.")
