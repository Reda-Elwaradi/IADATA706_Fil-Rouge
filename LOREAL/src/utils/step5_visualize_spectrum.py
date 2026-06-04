import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

# --- CONFIG ---
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
INPUT_CSV = os.path.join(ROOT_DIR, "outputs", "loreal_color_catalog.csv")
OUTPUT_IMG = os.path.join(ROOT_DIR, "outputs", "loreal_color_spectrum.png")

def parse_rgb_robust(val):
    """Nettoie et convertit n'importe quel format de chaîne RGB en array numpy"""
    try:
        # On enlève les crochets et on remplace les virgules par des espaces
        clean_val = val.replace('[', '').replace(']', '').replace(',', ' ')
        # On découpe par les espaces et on convertit en float
        return np.array([float(x) for x in clean_val.split()])
    except:
        return None

def main():
    print("📊 Génération de la visualisation du spectre...")
    
    if not os.path.exists(INPUT_CSV):
        print(f"❌ Catalogue introuvable à : {INPUT_CSV}")
        return

    # 1. Chargement
    df = pd.read_csv(INPUT_CSV)
    
    rgb_list = []
    print(f"🎨 Analyse de {len(df)} lignes...")

    for val in df['smart_color_rgb']:
        rgb = parse_rgb_robust(str(val))
        if rgb is not None and len(rgb) == 3:
            rgb_list.append(rgb / 255.0) # Normalisation 0-1
    
    if not rgb_list:
        print("❌ Échec : Impossible d'extraire les couleurs. Vérifiez le contenu du CSV.")
        # Petit debug pour toi :
        print(f"Exemple de contenu brut : {df['smart_color_rgb'].iloc[0]}")
        return
        
    rgb_array = np.array(rgb_list)
    print(f"✅ {len(rgb_array)} couleurs chargées avec succès.")

    # 2. Tri par Teinte (Hue) pour un bel effet arc-en-ciel
    hsv_array = mcolors.rgb_to_hsv(rgb_array)
    indices = np.lexsort((hsv_array[:, 2], hsv_array[:, 1], hsv_array[:, 0]))
    sorted_rgb = rgb_array[indices]

    # 3. Création de l'image (spectre horizontal)
    spectrum = sorted_rgb.reshape(1, -1, 3)
    
    plt.figure(figsize=(20, 6))
    plt.imshow(spectrum, aspect='auto')
    plt.axis('off')
    plt.title(f"Signature Chromatique L'Oréal\n{len(sorted_rgb)} teintes extraites via IA", 
              fontsize=16, fontweight='bold', pad=20)
    
    # 4. Sauvegarde
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"🎨 SPECTRE GÉNÉRÉ : {OUTPUT_IMG}")
    
    plt.show()

if __name__ == "__main__":
    main()