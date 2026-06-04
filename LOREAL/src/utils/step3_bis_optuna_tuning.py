import pandas as pd
import numpy as np
import os
import optuna
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_score

# --- CONFIG ---
SCRIPT_PATH = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_PATH)))
INPUT_FILE = os.path.join(ROOT_DIR, "data", "processed", "data_lip_labeled.parquet")

def objective(trial):
    # 1. Chargement des données (on le fait dans la fonction pour la propreté)
    df = pd.read_parquet(INPUT_FILE)
    df_train = df[df['label_status'] == 'done'].copy()
    X = np.stack(df_train['features_spatial'].values)
    y = df_train['manual_label_index'].values.astype(int)

    # 2. Espace de recherche (Search Space)
    param = {
        "iterations": trial.suggest_int("iterations", 400, 1200),
        "depth": trial.suggest_int("depth", 4, 8), # Profondeur modérée pour éviter l'overfitting
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-1, 10.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-1, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "verbose": 0,
        "random_seed": 42,
        "allow_writing_files": False
    }

    # 3. Évaluation par Cross-Validation (5-Fold)
    model = CatBoostClassifier(**param)
    
    # On utilise la moyenne de l'accuracy sur 5 plis
    score = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
    
    return score

def main():
    print("🧠 Lancement de l'Optimisation Bayésienne (Optuna)...")
    
    if not os.path.exists(INPUT_FILE):
        print("❌ Fichier introuvable.")
        return

    # Création de l'étude
    study = optuna.create_study(direction="maximize")
    
    # n_trials=50 est un bon compromis entre temps et précision
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    print("\n" + "="*40)
    print("🏆 MEILLEURS PARAMÈTRES TROUVÉS :")
    for key, value in study.best_params.items():
        print(f"   {key}: {value}")
    print(f"📈 MEILLEURE ACCURACY (CV Moyenne) : {study.best_value*100:.2f}%")
    print("="*40)

    # Sauvegarde des paramètres dans un fichier pour ton rapport
    params_path = os.path.join(ROOT_DIR, "outputs", "best_params_catboost.txt")
    os.makedirs(os.path.dirname(params_path), exist_ok=True)
    with open(params_path, "w") as f:
        f.write(str(study.best_params))
    
    print(f"💾 Paramètres sauvegardés dans : {params_path}")

if __name__ == "__main__":
    main()