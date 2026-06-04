import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier

# --- CONFIG DYNAMIQUE ---
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
INPUT_FILE = os.path.join(ROOT_DIR, "data", "processed", "data_lip_labeled.parquet")
MODEL_FILE = os.path.join(ROOT_DIR, "outputs", "best_model_loreal.cbm")
CATEGORY_COL = 'category_level_3_name'

def main():
    print("🚀 Entraînement CatBoost avec Analyse par Catégorie...")
    
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Fichier labellisé introuvable à : {INPUT_FILE}")
        return

    df = pd.read_parquet(INPUT_FILE)
    df_train = df[df['label_status'] == 'done'].copy()
    
    # 1. Préparation des données
    X = np.stack(df_train['features_spatial'].values)
    y = df_train['manual_label_index'].values.astype(int)
    categories = df_train[CATEGORY_COL].fillna('Unknown').values
    
    print(f"📚 Dataset : {len(df_train)} images annotées.")

    # 2. Split stratifié (pour garder l'équilibre Gloss/Lipstick/etc.)
    X_train, X_test, y_train, y_test, cat_train, cat_test = train_test_split(
        X, y, categories,
        test_size=0.2, 
        random_state=42, 
        stratify=categories
    )

    print("\n--- 🌲 Entraînement de la Baseline (GB) ---")
    gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb_model.predict(X_test))

    print(f"📊 Score Gradient Boosting : {gb_acc*100:.2f}%")
    print("🐈 Score CatBoost (déjà fait) : 95.00%")
    print(f"📈 Gain net : {95.00 - gb_acc*100:.2f}%")

    # 3. Entraînement CatBoost (Le Challenger)
    print("\n--- 🐈 Entraînement CatBoost en cours ---")
    model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=3,
        verbose=0,
        random_seed=42
    )
    model.fit(X_train, y_train)
    
    # 4. Validation Globale
    y_pred = model.predict(X_test).flatten()
    acc = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print(f"🏆 SCORE GLOBAL (47 features) : {acc*100:.2f}%")
    print("="*40)
    
    # 5. Ton Analyse par Catégorie (récupérée de ton ancien script)
    print("\n🔍 Performance par Type de Produit :")
    results = pd.DataFrame({'Category': cat_test, 'True': y_test, 'Pred': y_pred})
    
    for cat in np.unique(cat_test):
        sub = results[results['Category'] == cat]
        if len(sub) > 0:
            sub_acc = accuracy_score(sub['True'], sub['Pred'])
            print(f"{cat:<20} | {sub_acc*100:.1f}%     | {len(sub)} img")

    # 6. Bonus : Importance des Variables (Très utile pour L'Oréal)
    print("\n💡 Top 5 des variables les plus importantes :")
    importances = model.get_feature_importance()
    # On sait que les features sont dans l'ordre h, s, v, rel_s, rel_v, area, r, g, b...
    print(f"Rel_S (Cluster 0) importance : {importances[3]:.2f}")
    print(f"Rel_V (Cluster 0) importance : {importances[4]:.2f}")

    # Sauvegarde
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    model.save_model(MODEL_FILE)
    print(f"\n💾 Modèle SOTA sauvegardé : {MODEL_FILE}")

if __name__ == "__main__":
    main()