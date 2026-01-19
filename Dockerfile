# Image de base Python légère
FROM python:3.9-slim

# Répertoire de travail
WORKDIR /app

# Installation des dépendances système pour le script bash
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    && rm -rf /var/lib/apt/lists/*

# Copie des requirements et installation
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du dataset et du code source
COPY yield_df.csv .
COPY . .

# Copie et permissions du script d'entrée
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

# Variables d'environnement
ENV FORCE_RETRAIN=false
ENV AUTO_UPDATE_DATASET=false
# Variables Kaggle - à définir au runtime via --env-file ou -e
# NE PAS hardcoder les valeurs ici !

# Exposition du port
EXPOSE 8000

# Point d'entrée : script qui gère l'entraînement automatique + API
ENTRYPOINT ["./entrypoint.sh"]
