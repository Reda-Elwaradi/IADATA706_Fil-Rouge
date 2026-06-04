import pandas as pd
import numpy as np
import os
from rembg import remove
from PIL import Image
from sklearn.cluster import KMeans
from skimage import color
from tqdm import tqdm
import warnings
from sklearn.metrics import pairwise_distances_argmin

warnings.filterwarnings("ignore")

# --- CONFIG ---
# On récupère le chemin absolu du script
SCRIPT_PATH = os.path.abspath(__file__) 
# On remonte de 3 niveaux pour arriver à la racine du projet (utils -> src -> LOREAL)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))

# Chemins vers les données (selon ton arborescence)
INPUT_PARQUET = os.path.join(ROOT_DIR, "data", "raw", "data.parquet")
IMAGE_DIR = os.path.join(ROOT_DIR, "data", "raw", "images")

# Chemin de sortie (on le met dans 'processed' car il est enrichi)
OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True) # Crée le dossier s'il n'existe pas
OUTPUT_PARQUET = os.path.join(OUTPUT_DIR, "data_lip_features.parquet")

N_CLUSTERS = 5 

def get_hsv(rgb):
    """RGB [0-255] -> HSV [0-1]"""
    rgb_norm = np.array(rgb).reshape(1, 1, 3) / 255.0
    return color.rgb2hsv(rgb_norm)[0][0]

def process_image_complete(img_path):
    if not os.path.exists(img_path): 
        return None, None, None

    try:
        # 1. RemBG & Nettoyage
        img_pil = Image.open(img_path).convert("RGB")
        img_no_bg = remove(img_pil)
        img_np = np.array(img_no_bg)
        
        rgb = img_np[:, :, :3]
        alpha = img_np[:, :, 3]
        
        mask = (alpha > 10)
        valid_pixels = rgb[mask]
        
        if len(valid_pixels) < 50: 
            return None, None, None

        # --- NOUVEAU : CALCUL DES RÉFÉRENTIELS DE L'IMAGE ---
        # On calcule le HSV moyen de TOUTE la zone produit pour comparer
        valid_pixels_norm = valid_pixels.reshape(-1, 1, 3) / 255.0
        hsv_all = color.rgb2hsv(valid_pixels_norm).reshape(-1, 3)
        avg_s = np.mean(hsv_all[:, 1])
        avg_v = np.mean(hsv_all[:, 2])
        # Sécurité division par zéro
        avg_s = max(avg_s, 0.001)
        avg_v = max(avg_v, 0.001)

        # 2. KMeans (5 Clusters)
        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=1, random_state=42)
        kmeans.fit(valid_pixels)
        
        # Logique KNN pour pixel réel
        fake_centers = kmeans.cluster_centers_
        closest_indices = pairwise_distances_argmin(fake_centers, valid_pixels)
        raw_centers = valid_pixels[closest_indices].astype(int)
        
        # 3. Calcul des Surfaces
        counts = np.bincount(kmeans.labels_, minlength=N_CLUSTERS)
        raw_props = counts / len(valid_pixels)

        # 4. PRÉPARATION & TRI
        candidates = []
        for i in range(N_CLUSTERS):
            c = raw_centers[i]
            p = raw_props[i]
            h, s, v = get_hsv(c)
            
            # --- NOUVEAU : FEATURES RELATIVES ---
            rel_s = s / avg_s
            rel_v = v / avg_v
            
            candidates.append({
                'rgb': c.tolist(),
                'h': h, 's': s, 'v': v, 
                'rel_s': rel_s, 'rel_v': rel_v, # On stocke les ratios
                'area': p
            })

        # TRI par saturation décroissante
        candidates.sort(key=lambda x: x['s'], reverse=True)

        # 5. Construction du Vecteur X (Désormais 47 variables)
        feature_vector = []
        for c in candidates:
            # 9 features par cluster : h, s, v, rel_s, rel_v, area, r, g, b
            feature_vector.extend([
                c['h'], c['s'], c['v'], 
                c['rel_s'], c['rel_v'], 
                c['area'], 
                c['rgb'][0], c['rgb'][1], c['rgb'][2]
            ])
        
        # Deltas entre les deux plus saturés
        feature_vector.append(candidates[0]['s'] - candidates[1]['s'])
        feature_vector.append(candidates[0]['area'] - candidates[1]['area'])

        return [c['rgb'] for c in candidates], [c['area'] for c in candidates], feature_vector

    except Exception as e:
        print(f"Erreur sur {img_path}: {e}")
        return None, None, None

def main():
    print(f"🚀 Extraction K={N_CLUSTERS} avec Relative Features")
    print("⏳ Relancement nécessaire pour capter les couleurs difficiles...")
    
    if not os.path.exists(INPUT_PARQUET):
        print("❌ Fichier data.parquet introuvable.")
        return

    df = pd.read_parquet(INPUT_PARQUET)
    if 'category_level_2_name' in df.columns:
        df = df[df['category_level_2_name'] == 'Lip'].copy()
    
    # # Test rapide sur 100 images avant le grand saut
    # df = df.head(100)
        
    all_centers = []
    all_areas = []
    all_features = []
    
    print(f"⚡ Traitement de {len(df)} images...")
    
    for filename in tqdm(df['image_filename']):
        path = os.path.join(IMAGE_DIR, str(filename))
        centers, areas, feats = process_image_complete(path)
        all_centers.append(centers)
        all_areas.append(areas)
        all_features.append(feats)
        
    df['kmeans_centers'] = all_centers
    df['kmeans_areas'] = all_areas
    df['features_spatial'] = all_features
    
    df_clean = df[df['features_spatial'].notna()].copy()
    
    df_clean.to_parquet(OUTPUT_PARQUET)
    print(f"💾 Sauvegardé sous : {OUTPUT_PARQUET}")
    print("👉 Vous pouvez maintenant labelliser avec beaucoup plus de succès.")

if __name__ == "__main__":
    main()