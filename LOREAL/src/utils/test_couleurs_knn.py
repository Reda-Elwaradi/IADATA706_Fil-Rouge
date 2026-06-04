import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from rembg import remove
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from skimage import color
import warnings

warnings.filterwarnings("ignore")

# --- CONFIG ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) # On est dans LOREAL/src/utils
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../")) # On remonte à LOREAL

INPUT_PARQUET = os.path.join(PROJECT_ROOT, "data", "raw", "data.parquet")

# Je suppose que le dossier "images" est aussi dans "data/raw/images"
# (Modifiez "raw" par un autre dossier si vos images sont ailleurs)
IMAGE_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "images") 

# Pour le script principal, on sauvegardera le résultat ici :
OUTPUT_PARQUET = os.path.join(PROJECT_ROOT, "data", "processed", "data_lip_features.parquet")

N_CLUSTERS = 5 

def get_hsv(rgb):
    rgb_norm = np.array(rgb).reshape(1, 1, 3) / 255.0
    return color.rgb2hsv(rgb_norm)[0][0]

def process_image_test(img_path):
    """Même fonction que process_image_complete mais allégée pour le test"""
    if not os.path.exists(img_path): return None, None
    try:
        img_pil = Image.open(img_path).convert("RGB")
        img_no_bg = remove(img_pil)
        img_np = np.array(img_no_bg)
        
        rgb = img_np[:, :, :3]
        alpha = img_np[:, :, 3]
        mask = (alpha > 10)
        valid_pixels = rgb[mask]
        
        if len(valid_pixels) < 50: return None, None

        # KMeans + PLUS PROCHE VOISIN (La nouvelle logique)
        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=1, random_state=42)
        kmeans.fit(valid_pixels)
        
        fake_centers = kmeans.cluster_centers_
        closest_pixel_indices = pairwise_distances_argmin(fake_centers, valid_pixels)
        raw_centers = valid_pixels[closest_pixel_indices].astype(int)
        
        counts = np.bincount(kmeans.labels_, minlength=N_CLUSTERS)
        raw_props = counts / len(valid_pixels)

        candidates = []
        for i in range(N_CLUSTERS):
            c = raw_centers[i]
            candidates.append({
                'rgb': c.tolist(),
                's': get_hsv(c)[1], # On utilise la saturation pour le tri
                'area': raw_props[i]
            })

        # Tri par saturation décroissante
        candidates.sort(key=lambda x: x['s'], reverse=True)

        return [c['rgb'] for c in candidates], [c['area'] for c in candidates]
    except Exception as e:
        print(f"Erreur sur {img_path}: {e}")
        return None, None

def main():
    print("🔍 Lancement du test visuel...")
    df = pd.read_parquet(INPUT_PARQUET)
    if 'category_level_2_name' in df.columns:
        df = df[df['category_level_2_name'] == 'Eye'].copy()
    
    # Prendre 5 images au hasard
    sample_df = df.sample(10)

    # im1 = '2ab909466b5a74213fc5a4ed63116fb9effe9593999ef740357aef9cae696dca.jpeg'
    # im2 = '72aa779a7c65c05dd043ab37c42b8988e8145020680ea11e95b69547c3b905c6.jpeg'
    # im3 = 'fab858d000fe3b9f707dae8177e7e3cf0eaf24813e6f87ee831642b015ce92c7.jpeg'

    # Remplace par des noms de fichiers réels que tu as repérés
    # target_files = [im1, im2, im3]
    # sample_df = df[df['image_filename'].isin(target_files)]

    
    for filename in sample_df['image_filename']:
        img_path = os.path.join(IMAGE_DIR, str(filename))
        centers, areas = process_image_test(img_path)
        
        if centers is None:
            continue
            
        # --- AFFICHAGE VISUEL ---
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # 1. Afficher l'image
        img = Image.open(img_path)
        axes[0].imshow(img)
        axes[0].axis('off')
        axes[0].set_title(f"Image Originale\n{filename}")
        
        # 2. Afficher la palette de couleurs
        axes[1].axis('off')
        axes[1].set_title("Vraies couleurs extraites (Tri: + Vif au + Gris)")
        
        for i, (col, area) in enumerate(zip(centers, areas)):
            # Normalisation RGB [0-255] vers [0-1] pour matplotlib
            color_norm = [c / 255.0 for c in col]
            
            # Dessiner un rectangle de couleur
            rect = patches.Rectangle((0, 4 - i), 1, 0.8, facecolor=color_norm, edgecolor='black')
            axes[1].add_patch(rect)
            
            # Ajouter le texte (Proportion et code RGB)
            axes[1].text(1.2, 4 - i + 0.4, f"Prop: {area:.1%} | RGB: {col}", 
                         verticalalignment='center', fontsize=12, fontweight='bold')
            
        axes[1].set_xlim(0, 3)
        axes[1].set_ylim(-0.5, 5)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()