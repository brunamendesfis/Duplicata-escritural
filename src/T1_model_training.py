# src/T1_model_training.py

import os
import sys
import pickle
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

def train_and_evaluate_model(df, features):
    """
    Trains the Random Forest model to predict risk and saves the model.
    """
    print("Starting risk model training...")
    
    # --- 1. Separate Features (X) and Target (y) ---
    X = df[features]
    y = df['risk_target']
    
    # --- 2. Split into Training and Testing Data ---
    # Used 80% for training and 20% for testing/evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                        random_state=42, stratify=y)
    
    # --- 3. Train the Model (Random Forest) ---
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # --- 4. Evaluate the Model ---
    y_pred = model.predict(X_test)
    
    # Evaluation: We check how well the model predicts risk on the test set.
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk'], output_dict=True)
    
    # --- 5. Save the Trained Model ---
    
    # Create the models folder if it doesn't exist
    model_path = 'models'
    os.makedirs(model_path, exist_ok=True)
    
    model_filename = os.path.join(model_path, 'risk_model_rf.pkl')
    with open(model_filename, 'wb') as file:
        pickle.dump(model, file)
        
    print(f"\nTrained model saved to: {model_filename}")
    
    return model, accuracy, report

def predict_new_data(model, features, n_new_companies=100):
    """
    Simulates a new data entry (duplicatas) and generates risk predictions.
    """
    print(f"Simulating {n_new_companies} new duplicatas for prediction...")
    
    # Reuses the simulation logic to generate new data that would be evaluated
    from src.T3_feature_engineering import generate_and_save_data
    
    df_new, _ = generate_and_save_data(N_COMPANIES=n_new_companies, seed=99) 
    
    # We use ONLY the features for prediction
    X_new = df_new[features]
    
    # Prediction: Probability of being High Risk (class 1)
    df_new['risk_score'] = model.predict_proba(X_new)[:, 1]
    
    # Final classification (above 50% chance, we classify as High Risk)
    df_new['predicted_risk'] = (df_new['risk_score'] >= 0.5).astype(int)
    
    return df_new[['company_id', 'current_ratio', 'debt_to_asset_ratio', 'payment_delay_days', 'risk_score', 'predicted_risk']]


if __name__ == '__main__':
    # Test block: if the script is run directly
    
    # 1. Load the processed data from Task 3
    file_path = 'data/processed/processed_credit_data.csv'
    if not os.path.exists(file_path):
        print("Data file not found. Run T3_feature_engineering.py first.")
    else:
        df_processed = pd.read_csv(file_path)
        
        # The features the model should use
        model_features = ['current_ratio', 'debt_to_asset_ratio', 'asset_turnover', 'payment_delay_days', 'equity_to_asset_ratio']
        
        # 2. Train and save the model
        trained_model, accuracy = train_and_evaluate_model(df_processed, model_features)
        
        # 3. Prediction on new data (simulating the arrival of duplicatas)
        df_predictions = predict_new_data(trained_model, model_features, n_new_companies=50)
        
        print("\n--- 5 Risk Predictions for New Duplicatas ---")
        print(df_predictions.head())