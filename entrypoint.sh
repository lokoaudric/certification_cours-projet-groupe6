#!/bin/bash

echo "=== Démarrage du conteneur Yield Prediction ==="

# Fonction pour vérifier si les modèles existent
check_models_exist() {
    if [ -f "random_forest_model.pkl" ] && [ -f "xgboost_model.pkl" ] && [ -f "label_encoder_area.pkl" ] && [ -f "label_encoder_item.pkl" ]; then
        return 0
    else
        return 1
    fi
}

# Variable pour savoir si on doit réentraîner
NEED_RETRAIN=false

# 1. Vérification et mise à jour du dataset depuis Kaggle (si configuré)
if [ "$AUTO_UPDATE_DATASET" = "true" ]; then
    echo ">>> Vérification des mises à jour du dataset depuis Kaggle..."
    python update_dataset.py
    
    # Vérifier si le fichier flag existe (indique une mise à jour)
    if [ -f "/tmp/dataset_updated" ]; then
        NEED_RETRAIN=true
        echo ">>> Dataset mis à jour depuis Kaggle, réentraînement nécessaire."
        rm -f /tmp/dataset_updated
    fi
fi

# 2. Vérification si les modèles existent
if ! check_models_exist; then
    echo ">>> Modèles non trouvés. Lancement de l'entraînement automatique..."
    NEED_RETRAIN=true
else
    echo ">>> Modèles existants détectés."
fi

# 3. Option pour forcer le réentraînement via variable d'environnement
if [ "$FORCE_RETRAIN" = "true" ]; then
    echo ">>> FORCE_RETRAIN activé. Réentraînement forcé..."
    NEED_RETRAIN=true
fi

# 4. Réentraînement si nécessaire
if [ "$NEED_RETRAIN" = "true" ]; then
    echo ">>> Lancement de l'entraînement des modèles..."
    python regenerate_models.py
    echo ">>> Entraînement terminé !"
fi

echo "=== Lancement de l'API FastAPI ==="
exec uvicorn api:app --host 0.0.0.0 --port 8000
