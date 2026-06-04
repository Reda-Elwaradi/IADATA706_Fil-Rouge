import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from rembg import remove
from PIL import Image
from sklearn.cluster import KMeans
from skimage import color
import warnings

warnings.filterwarnings("ignore")

# --- CONFIG ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) 
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../")) 

INPUT_PARQUET = os.path.join(PROJECT_ROOT, "data", "raw", "data.parquet")
IMAGE_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "images") 
OUTPUT_PARQUET = os.path.join(PROJECT_ROOT, "data", "processed", "data_lip_features.parquet")

N_CLUSTERS = 5 

def get_hsv(rgb):
    rgb_norm = np.array(rgb).reshape(1, 1, 3) / 255.0
    return color.rgb2hsv(rgb_norm)[0][0]

def process_image_test_expert(img_path):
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

        # 1. KMeans standard pour grouper les zones
        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=1, random_state=42)
        kmeans.fit(valid_pixels)
        labels = kmeans.labels_
        
        # 2. LOGIQUE EXPERTE : Le pixel le plus saturé (sans ombre/reflet)
        raw_centers = []
        
        # Conversion massive de tous les pixels en HSV pour aller vite
        valid_pixels_norm = valid_pixels.reshape(-1, 1, 3) / 255.0
        hsv_pixels = color.rgb2hsv(valid_pixels_norm).reshape(-1, 3)
        
        for i in range(N_CLUSTERS):
            cluster_indices = np.where(labels == i)[0]
            
            # Sécurité si un cluster est vide
            if len(cluster_indices) == 0:
                raw_centers.append(kmeans.cluster_centers_[i])
                continue
                
            cluster_hsv = hsv_pixels[cluster_indices]
            cluster_rgb = valid_pixels[cluster_indices]
            
            # Filtre Magique : On ignore les noirs (V < 0.15) et les blancs purs (V > 0.95 et S < 0.1)
            valid_mask = (cluster_hsv[:, 2] > 0.15) & ~((cluster_hsv[:, 2] > 0.95) & (cluster_hsv[:, 1] < 0.1))
            
            # Si le filtre élimine tout (ex: le bouchon est 100% noir), on annule le filtre
            if not np.any(valid_mask):
                valid_mask = np.ones(len(cluster_indices), dtype=bool)
                
            filtered_hsv = cluster_hsv[valid_mask]
            filtered_rgb = cluster_rgb[valid_mask]
            
            # On prend le pixel avec la SATURATION MAX dans ce qui reste
            # best_pixel_idx = np.argmax(filtered_hsv[:, 1]) 

            # On cherche la CHROMA MAX (S * V) pour ignorer les ombres très saturées
            chroma = filtered_hsv[:, 1] * filtered_hsv[:, 2]
            best_pixel_idx = np.argmax(chroma)

            raw_centers.append(filtered_rgb[best_pixel_idx])
            
        raw_centers = np.array(raw_centers).astype(int)
        
        # 3. Calcul des proportions (basé sur le KMeans original)
        counts = np.bincount(kmeans.labels_, minlength=N_CLUSTERS)
        raw_props = counts / len(valid_pixels)

        # 4. Formatage et Tri
        candidates = []
        for i in range(N_CLUSTERS):
            c = raw_centers[i]
            h, s, v = get_hsv(c) # On déballe proprement !
            candidates.append({
                'rgb': c.tolist(),
                's': s,
                'area': raw_props[i]
            })

        # Tri par saturation décroissante (Le plus vif en premier)
        candidates.sort(key=lambda x: x['s'], reverse=True)

        return [c['rgb'] for c in candidates], [c['area'] for c in candidates]
    
    except Exception as e:
        print(f"Erreur sur {img_path}: {e}")
        return None, None

def main():
    print("🔍 Lancement du test visuel (Mode Expert Beauté)...")
    df = pd.read_parquet(INPUT_PARQUET)
    if 'category_level_2_name' in df.columns:
        df = df[df['category_level_2_name'] == 'Lip'].copy()
    
    # Prendre 5 images au hasard
    # sample_df = df.sample(5, random_state=42)

    im1 = '2ab909466b5a74213fc5a4ed63116fb9effe9593999ef740357aef9cae696dca.jpeg'
    im2 = '72aa779a7c65c05dd043ab37c42b8988e8145020680ea11e95b69547c3b905c6.jpeg'
    im3 = 'fab858d000fe3b9f707dae8177e7e3cf0eaf24813e6f87ee831642b015ce92c7.jpeg'

    # Remplace par des noms de fichiers réels que tu as repérés
    target_files = [im1, im2, im3]
    sample_df = df[df['image_filename'].isin(target_files)]

    
    for filename in sample_df['image_filename']:
        img_path = os.path.join(IMAGE_DIR, str(filename))
        centers, areas = process_image_test_expert(img_path)
        
        if centers is None:
            continue
            
        # --- AFFICHAGE VISUEL ---
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        img = Image.open(img_path)
        axes[0].imshow(img)
        axes[0].axis('off')
        axes[0].set_title(f"Image Originale\n{filename}")
        
        axes[1].axis('off')
        axes[1].set_title("Couleurs Expertes (Filtre Lumière + Max Saturation)")
        
        for i, (col, area) in enumerate(zip(centers, areas)):
            color_norm = [c / 255.0 for c in col]
            rect = patches.Rectangle((0, 4 - i), 1, 0.8, facecolor=color_norm, edgecolor='black')
            axes[1].add_patch(rect)
            
            axes[1].text(1.2, 4 - i + 0.4, f"Prop: {area:.1%} | RGB: {col}", 
                         verticalalignment='center', fontsize=12, fontweight='bold')
            
        axes[1].set_xlim(0, 3)
        axes[1].set_ylim(-0.5, 5)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()