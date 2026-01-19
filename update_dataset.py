"""
Script de mise à jour automatique du dataset depuis Kaggle.
Télécharge le dataset uniquement si celui-ci a changé (basé sur un hash MD5).
"""
import os
import hashlib
import subprocess
import sys
import json
from datetime import datetime

# Configuration
KAGGLE_DATASET = "patelris/crop-yield-prediction-dataset"  # Dataset Kaggle "crop-yield-prediction-99"
DATASET_FILENAME = "yield_df.csv"
HASH_FILE = "dataset_hash.json"
DOWNLOAD_DIR = "/tmp/kaggle_download"
UPDATE_FLAG_FILE = "/tmp/dataset_updated"

def calculate_file_hash(filepath):
    """Calcule le hash MD5 d'un fichier."""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except FileNotFoundError:
        return None

def get_stored_hash():
    """Récupère le hash stocké du dataset précédent."""
    if os.path.exists(HASH_FILE):
        with open(HASH_FILE, "r") as f:
            data = json.load(f)
            return data.get("hash"), data.get("last_update")
    return None, None

def save_hash(file_hash):
    """Sauvegarde le hash du dataset actuel."""
    with open(HASH_FILE, "w") as f:
        json.dump({
            "hash": file_hash,
            "last_update": datetime.now().isoformat()
        }, f)

def download_dataset_from_kaggle():
    """Télécharge le dataset depuis Kaggle."""
    print(f"📥 Téléchargement du dataset depuis Kaggle: {KAGGLE_DATASET}")
    
    # Créer le répertoire de téléchargement
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    try:
        # Utilisation de l'API Kaggle
        result = subprocess.run([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", DOWNLOAD_DIR,
            "--unzip"
        ], capture_output=True, text=True, timeout=300)
        
        if result.returncode != 0:
            print(f"❌ Erreur Kaggle: {result.stderr}")
            return None
        
        print(f"✅ Téléchargement réussi!")
        
        # Trouver le fichier CSV téléchargé
        for root, dirs, files in os.walk(DOWNLOAD_DIR):
            for file in files:
                if file.endswith('.csv'):
                    return os.path.join(root, file)
        
        print("❌ Aucun fichier CSV trouvé dans le téléchargement")
        return None
        
    except subprocess.TimeoutExpired:
        print("❌ Timeout lors du téléchargement")
        return None
    except Exception as e:
        print(f"❌ Erreur lors du téléchargement: {e}")
        return None

def check_and_update_dataset():
    """
    Vérifie si le dataset a changé et le met à jour si nécessaire.
    Retourne True si le dataset a été mis à jour, False sinon.
    """
    print("=" * 50)
    print("🔄 Vérification de mise à jour du dataset")
    print("=" * 50)
    
    # Hash du dataset actuel
    current_hash = calculate_file_hash(DATASET_FILENAME)
    stored_hash, last_update = get_stored_hash()
    
    if current_hash:
        print(f"📊 Hash actuel du dataset: {current_hash[:16]}...")
    else:
        print("⚠️ Aucun dataset local trouvé")
    
    if stored_hash:
        print(f"📋 Hash stocké: {stored_hash[:16]}... (màj: {last_update})")
    
    # Télécharger le nouveau dataset depuis Kaggle
    downloaded_file = download_dataset_from_kaggle()
    
    if not downloaded_file:
        print("⚠️ Impossible de télécharger le dataset. Utilisation du dataset existant.")
        return False
    
    # Calculer le hash du nouveau dataset
    new_hash = calculate_file_hash(downloaded_file)
    print(f"📊 Hash du nouveau dataset: {new_hash[:16]}...")
    
    # Comparer les hashs
    if new_hash != current_hash:
        print("🆕 Le dataset a changé ! Mise à jour en cours...")
        
        # Remplacer l'ancien dataset
        import shutil
        shutil.copy(downloaded_file, DATASET_FILENAME)
        
        # Sauvegarder le nouveau hash
        save_hash(new_hash)
        
        # Créer un fichier flag pour indiquer la mise à jour
        with open(UPDATE_FLAG_FILE, "w") as f:
            f.write("updated")
        
        print("✅ Dataset mis à jour avec succès!")
        return True
    else:
        print("✅ Le dataset n'a pas changé. Pas de mise à jour nécessaire.")
        save_hash(current_hash)
        # Supprimer le flag s'il existe
        if os.path.exists(UPDATE_FLAG_FILE):
            os.remove(UPDATE_FLAG_FILE)
        return False

def needs_retraining():
    """
    Vérifie si un réentraînement est nécessaire.
    Retourne True si le dataset a changé depuis le dernier entraînement.
    """
    return check_and_update_dataset()

if __name__ == "__main__":
    # Vérification des credentials Kaggle via variables d'environnement
    kaggle_username = os.environ.get("KAGGLE_USERNAME")
    kaggle_key = os.environ.get("KAGGLE_KEY")
    kaggle_config = os.path.expanduser("~/.kaggle/kaggle.json")
    
    # Créer le fichier de config Kaggle si les variables d'environnement sont définies
    if kaggle_username and kaggle_key:
        os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
        with open(kaggle_config, "w") as f:
            json.dump({"username": kaggle_username, "key": kaggle_key}, f)
        os.chmod(kaggle_config, 0o600)
        print("✅ Configuration Kaggle créée depuis les variables d'environnement")
    elif not os.path.exists(kaggle_config):
        print("⚠️ Configuration Kaggle non trouvée.")
        print("Pour configurer Kaggle:")
        print("1. Allez sur https://www.kaggle.com/account")
        print("2. Créez un token API (Create New API Token)")
        print("3. Placez kaggle.json dans ~/.kaggle/")
        print("\nOu définissez les variables d'environnement:")
        print("  KAGGLE_USERNAME=votre_username")
        print("  KAGGLE_KEY=votre_api_key")
        sys.exit(1)
    
    # Test de mise à jour
    updated = check_and_update_dataset()
    
    # Code de sortie pour l'entrypoint
    if updated:
        print("\n🔔 Réentraînement des modèles nécessaire!")
        sys.exit(0)  # Succès avec mise à jour
    else:
        print("\n✅ Aucun réentraînement nécessaire.")
        sys.exit(0)  # Succès sans mise à jour
