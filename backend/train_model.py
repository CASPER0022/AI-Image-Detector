import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from core import extract_advanced_features

def load_data():
    X = []
    y = []
    
    # 0 = Real, 1 = AI
    folders = {
        "calibration_images/real": 0,
        "calibration_images/ai": 1
    }
    
    for folder, label in folders.items():
        if not os.path.exists(folder):
            print(f"Warning: Folder {folder} not found.")
            continue
            
        for filename in os.listdir(folder):
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                continue
                
            file_path = os.path.join(folder, filename)
            try:
                features = extract_advanced_features(file_path)
                X.append(features)
                y.append(label)
                print(f"Extracted features for {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("=== HYBRID ML TRAINING SCRIPT ===")
    X, y = load_data()
    
    if len(X) < 4:
        print("\n[ERROR] Not enough images to train! Please add at least a few images to both folders.")
        exit(1)
        
    print(f"\nSuccessfully loaded {len(X)} images ({sum(y==0)} Real, {sum(y==1)} AI).")
    print("Training Random Forest Classifier...")
    
    # Initialize Random Forest
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    # Print cross validation if we have enough samples in both classes
    if sum(y==0) >= 2 and sum(y==1) >= 2:
        cv_folds = min(3, min(sum(y==0), sum(y==1)))
        if cv_folds >= 2:
            scores = cross_val_score(model, X, y, cv=cv_folds)
            print(f"Cross-Validation Accuracy: {scores.mean()*100:.1f}%")
        
    # Train on all data
    model.fit(X, y)
    
    # Save the model
    joblib.dump(model, "rf_model.pkl")
    print("\n[SUCCESS] Model trained and saved as 'rf_model.pkl'!")
    print("Now update main.py to use this model.")
