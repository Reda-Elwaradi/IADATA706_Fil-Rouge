import pandas as pd
import numpy as np
import os
from catboost import CatBoostClassifier

# --- CONFIG DYNAMIQUE ---
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))

# Entrées
FEATURES_FILE = os.path.join(ROOT_DIR, "data", "processed", "data_lip_features.parquet")
MODEL_FILE = os.path.join(ROOT_DIR, "outputs", "best_model_loreal.cbm")

# Sorties
# On génère un fichier "Gold" complet et un catalogue léger en CSV pour le marketing
FINAL_PARQUET = os.path.join(ROOT_DIR, "data", "processed", "data_lip_gold.parquet")
FINAL_CSV = os.path.join(ROOT_DIR, "outputs", "loreal_color_catalog.csv")

def rgb_to_hex(rgb):
    """Convertit une liste [R, G, B] en format hexadécimal #RRGGBB"""
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

def main():
    print("💎 Lancement de l'Inférence Massive (Mode SOTA)...")
    
    if not os.path.exists(FEATURES_FILE) or not os.path.exists(MODEL_FILE):
        print(f"❌ Erreur : Fichiers manquants.\nFeatures: {os.path.exists(FEATURES_FILE)}\nModèle: {os.path.exists(MODEL_FILE)}")
        return

    # 1. Chargement
    df = pd.read_parquet(FEATURES_FILE)
    model = CatBoostClassifier()
    model.load_model(MODEL_FILE)
    
    print(f"🧠 Application du modèle CatBoost sur {len(df)} produits...")
    
    # 2. Préparation des données (Vecteur X de 47 variables)
    X = np.stack(df['features_spatial'].values)
    
    # 3. Prédiction (L'IA choisit l'index de 0 à 4 pour chaque produit)
    predicted_indices = model.predict(X).flatten().astype(int)
    
    # 4. Extraction de la couleur choisie par l'IA
    smart_colors_rgb = []
    centers_col = df['kmeans_centers'].values
    
    for i, pred_idx in enumerate(predicted_indices):
        candidates = centers_col[i]
        # Sécurité : on s'assure que l'index ne dépasse pas le nombre de candidats
        idx = min(pred_idx, len(candidates) - 1)
        smart_colors_rgb.append(candidates[idx])
        
    df['smart_color_rgb'] = smart_colors_rgb
    df['smart_color_hex'] = df['smart_color_rgb'].apply(rgb_to_hex)
    df['manual_label_index_pred'] = predicted_indices # On garde une trace du choix (0, 1, 2...)
    
    # 5. Sauvegardes
    # Le Parquet contient tout (utile pour ton moteur de recherche)
    df.to_parquet(FINAL_PARQUET)
    
    # Le CSV est un "Livrable" propre pour L'Oréal
    columns_to_export = [
        'product_id', 'brand_name', 'category_level_3_name', 
        'shade_name', 'smart_color_hex', 'smart_color_rgb'
    ]
    df[columns_to_export].to_csv(FINAL_CSV, index=False)
    
    print("\n" + "="*40)
    print("✅ PRODUCTION TERMINÉE !")
    print(f"📂 Dataset complet (Parquet) : {FINAL_PARQUET}")
    print(f"📄 Catalogue exporté (CSV)     : {FINAL_CSV}")
    print("="*40)

    # Petit insight de fin de projet
    counts = df['manual_label_index_pred'].value_counts().sort_index()
    print("\n📊 Statistiques des décisions de l'IA :")
    for idx, count in counts.items():
        perc = (count / len(df)) * 100
        print(f"   - Candidat n°{idx+1} choisi : {count} fois ({perc:.1f}%)")

if __name__ == "__main__":
    main()