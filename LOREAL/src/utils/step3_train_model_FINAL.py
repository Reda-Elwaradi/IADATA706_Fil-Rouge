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
    print("🚀 Entraînement Final (Mode Production)...")
    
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

    # 2. Split pour validation (On garde ça pour ton rapport)
    X_train, X_test, y_train, y_test, cat_train, cat_test = train_test_split(
        X, y, categories,
        test_size=0.2, 
        random_state=42, 
        stratify=categories
    )

    # 3. Paramètres optimisés par Optuna
    optuna_params = {
        'iterations': 852,
        'depth': 7,
        'learning_rate': 0.0653713181127901,
        'l2_leaf_reg': 0.7475331681915589,
        'random_strength': 1.3944841445318799,
        'bagging_temperature': 0.20318183755572383,
        'verbose': 0,
        'random_seed': 42
    }

    # 4. Duel final (Validation sur 20% du dataset)
    print("\n--- 🌲 Baseline (GB) vs 🐈 CatBoost (Optuna) ---")
    
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb.predict(X_test))
    
    cb_val = CatBoostClassifier(**optuna_params).fit(X_train, y_train)
    cb_acc = accuracy_score(y_test, cb_val.predict(X_test))
    
    print(f"📊 Accuracy GB        : {gb_acc*100:.2f}%")
    print(f"📊 Accuracy CatBoost  : {cb_acc*100:.2f}% (Hyper-paramétré)")

    # 5. ENTRAÎNEMENT FINAL (Sur 100% des données annotées)
    print("\n🏗️  Entraînement du modèle de production sur TOUS les labels...")
    final_model = CatBoostClassifier(**optuna_params)
    final_model.fit(X, y) # Ici on utilise X et y complets

    # 6. Analyse des importances sur le modèle final
    print("\n💡 Importance des variables (Modèle Final) :")
    importances = final_model.get_feature_importance()
    print(f"Rel_S (Cluster 0) : {importances[3]:.2f}")
    print(f"Rel_V (Cluster 0) : {importances[4]:.2f}")

    # Sauvegarde
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    final_model.save_model(MODEL_FILE)
    print(f"\n💾 MODÈLE DE PRODUCTION SAUVEGARDÉ : {MODEL_FILE}")

if __name__ == "__main__":
    main()