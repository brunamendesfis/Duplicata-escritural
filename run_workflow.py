# run_workflow.py

import os
import sys
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from T4_report_generation import generate_report
from T3_feature_engineering import generate_and_save_data
from T1_model_training import train_and_evaluate_model, predict_new_data

print("--- Starting the Automation Workflow (3 -> 1 -> 4) ---")
print(f"Execution Directory: {os.getcwd()}")

MODEL_FEATURES = ['current_ratio', 'debt_to_asset_ratio', 'asset_turnover', 'payment_delay_days', 'equity_to_asset_ratio']
N_PREDICTIONS = 50 # Number of new duplicatas to simulate in the automation

try:
    # --- 1. Task 3: Feature Generation and Engineering ---
    print("\n[STEP 1/4] Executing Task 3: Generation and Saving of Processed Data...")
    df_processed, _ = generate_and_save_data(N_COMPANIES=5000, seed=42)
    
    # --- 2. Task 1: Model Training and Evaluation ---
    print("\n[STEP 2/4] Executing Task 1: Training the Risk Model...")
    trained_model, accuracy, report = train_and_evaluate_model(df_processed, MODEL_FEATURES)
    print(f"Trained Model Accuracy: {accuracy:.4f}")
    
    # --- 3. Task 1 (Prediction): Simulate New Input ---
    print("\n[STEP 3/4] Executing Task 1: Prediction on New Batch of Duplicatas...")
    df_predictions = predict_new_data(trained_model, MODEL_FEATURES, n_new_companies=N_PREDICTIONS)
    
    # --- 4. Task 4: Generative AI Report Generation ---
    print("\n[STEP 4/4] Executing Task 4: Automated Report Generation (AI)...")
    df_final_report = generate_report(df_predictions, output_filename='automated_credit_reports_FINAL.csv')
    
    # --- Conclusion ---
    print("\n--- Workflow Completed Successfully ---")
    print(f"Total records analyzed and reported: {len(df_final_report)}")
    print(f"Example of AI-Generated Assessment:\n{df_final_report.iloc[0]['credit_summary_ia']}")
    
except Exception as e:
    print(f"\n--- CRITICAL ERROR IN WORKFLOW ---")
    print(f"Execution failed: {e}")