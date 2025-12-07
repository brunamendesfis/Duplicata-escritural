# src/T4_report_generation.py

import os
import pandas as pd

def generate_ia_summary(company_data):
    """
    Generates a credit assessment summary using Generative AI.
    This function simulates the call to the AI API.
    """
    risk_score = company_data['risk_score'] * 100 # Convert to percentage
    predicted_risk = "HIGH" if company_data['predicted_risk'] == 1 else "LOW"
    
    # Crucial details for the assessment
    current_ratio = company_data['current_ratio']
    debt_to_asset = company_data['debt_to_asset_ratio']
    payment_delay = company_data['payment_delay_days']
    
    # Simulation of the input (prompt) for the Generative AI
    prompt = f"""
    Create an executive and decisive credit assessment summary, with a recommendation of 'APPROVE' or 'DENY',
    based on the following Duplicata Escritural data:
    - Predicted Risk (Score): {risk_score:.2f}% ({predicted_risk} Risk)
    - Current Ratio: {current_ratio:.2f}
    - Total Indebtedness (Debt-to-Asset Ratio): {debt_to_asset:.2f}
    - Average Payment Delay: {payment_delay} days
    
    The summary must be a maximum of 4 lines and focus on justifying the risk.
    """
    
    
    if predicted_risk == "HIGH":
        summary = f"RECOMMENDATION: DENY. The model indicated HIGH Risk ({risk_score:.0f}% chance). "\
                  f"Indebtedness is high ({debt_to_asset:.2f}) and the Short-Term Liquidity ({current_ratio:.2f}) "\
                  f"is insufficient to cover immediate obligations. Unacceptable credit risk."
    else:
        summary = f"RECOMMENDATION: APPROVE. The risk is LOW ({risk_score:.0f}% chance). "\
                  f"The Current Ratio ({current_ratio:.2f}) is healthy and Indebtedness ({debt_to_asset:.2f}) "\
                  f"is controlled. Payment history ({payment_delay} days) is good. Secure credit."
        
    return summary


def generate_report(df_predictions, output_filename='automated_credit_reports.csv'):
    """
    Applies the AI function to generate an assessment for each prediction record
    and saves the results to a CSV file.
    """
    print("Generating automated credit assessments...")
    
    # Apply the summary generation function row by row
    df_predictions['credit_summary_ia'] = df_predictions.apply(
        generate_ia_summary, 
        axis=1 # Apply the function row by row
    )
    
    # Select the relevant columns for the final report
    report_columns = ['company_id', 'predicted_risk', 'risk_score', 'current_ratio', 'debt_to_asset_ratio', 'credit_summary_ia']
    df_report = df_predictions[report_columns]
    
    # Save the final report
    output_path = 'data/processed' # Using 'processed' for intermediate reports
    file_path = os.path.join(output_path, output_filename)
    df_report.to_csv(file_path, index=False, encoding='utf-8')
    
    print(f"\nFinal report with AI assessments saved to: {file_path}")
    
    return df_report

if __name__ == '__main__':
    # Full simulation of Task 1 and Task 4 (for testing the flow)
    
    # Reuse T1 functions to get predictions
    from src.T1_model_training import train_and_evaluate_model, predict_new_data
    
    # 1. Load the data (Assuming T3 has already run)
    file_path_t3 = 'data/processed/processed_credit_data.csv'
    if not os.path.exists(file_path_t3):
        print("Error: Run T3_feature_engineering.py and T1_model_training.py first.")
    else:
        df_processed = pd.read_csv(file_path_t3)
        model_features = ['current_ratio', 'debt_to_asset_ratio', 'asset_turnover', 'payment_delay_days', 'equity_to_asset_ratio']
        
        # 2. Train (simulated) and get the model
        trained_model, _ = train_and_evaluate_model(df_processed, model_features)
        
        # 3. Predictions on new data
        df_predictions = predict_new_data(trained_model, model_features, n_new_companies=20)
        
        # 4. Generate the AI Report (Task 4)
        df_final_report = generate_report(df_predictions)
        
        print("\n--- Final Report Example (First 5 Rows) ---")
        print(df_final_report.head().to_string(max_colwidth=100))