# src/T3_feature_engineering.py

import os
import numpy as np
import pandas as pd

def generate_and_save_data(N_COMPANIES=5000, seed=42):
    """
    Generates synthetic financial data, calculates financial ratios (features), 
    and the target variable (risk_target). Saves the processed dataset 
    for model training (Task 1).
    """
    print(f"Generating {N_COMPANIES} company records.")
    np.random.seed(seed)
    
    # --- 1. Generation of Raw Variables ---
    data = {
        'company_id': np.arange(1, N_COMPANIES + 1),
        
        # Current Variables (Short-Term)
        'current_assets': np.random.lognormal(mean=10.0, sigma=1.5, size=N_COMPANIES),
        'current_liabilities': np.random.lognormal(mean=9.5, sigma=1.5, size=N_COMPANIES),
        
        # Total Variables
        'total_assets': np.random.lognormal(mean=10.5, sigma=1.7, size=N_COMPANIES),
        'total_liabilities': np.random.lognormal(mean=10.2, sigma=1.5, size=N_COMPANIES),
        
        # Performance Variable
        'net_revenue': np.random.lognormal(mean=11.0, sigma=1.8, size=N_COMPANIES),
        
        # History Variable
        'payment_delay_days': np.clip(np.random.gamma(shape=2, scale=5, size=N_COMPANIES).astype(int), 0, 90),
        
        # Categorical Variable for Context
        'industry_sector': np.random.choice(['Retail', 'Manufacturing', 'Services', 'Technology'], 
                                        size=N_COMPANIES, p=[0.3, 0.25, 0.35, 0.1]),
    }
    
    df = pd.DataFrame(data)

    # Adjust Balance Sheet logic to ensure Equity is mostly positive
    df['total_liabilities'] = np.where(
        df['total_liabilities'] >= df['total_assets'], 
        df['total_assets'] * np.random.uniform(0.5, 0.95), # If liabilities > assets, reduce liabilities
        df['total_liabilities']
    )
    
    # Calculate Shareholder's Equity
    df['net_equity'] = df['total_assets'] - df['total_liabilities']
    
    # --- 2. Calculation of Financial Ratios (Feature Engineering) ---
    
    # 1. Current Ratio (Short-Term Solvency)
    df['current_ratio'] = df['current_assets'] / df['current_liabilities']
    
    # 2. Debt-to-Asset Ratio
    df['debt_to_asset_ratio'] = df['total_liabilities'] / df['total_assets']
    
    # 3. Equity-to-Asset Ratio
    df['equity_to_asset_ratio'] = df['net_equity'] / df['total_assets']
    
    # 4. Asset Turnover
    df['asset_turnover'] = df['net_revenue'] / df['total_assets']

    # Apply clipping to stabilize data
    df['debt_to_asset_ratio'] = np.clip(df['debt_to_asset_ratio'], 0.1, 1.2)
    df['asset_turnover'] = np.clip(df['asset_turnover'], 0.1, 5.0)

    # --- 3. Creation of Synthetic Target Variable (Label) ---
    
    # Defining the rule the ML model must learn:
    # HIGH RISK (1) = Low Current Ratio AND High Debt AND Bad History
    high_risk_conditions_1 = (df['current_ratio'] < 1.1) & \
                             (df['debt_to_asset_ratio'] > 0.65) & \
                             (df['payment_delay_days'] > 15)
                           
    # High Risk (2) = Negative Equity
    high_risk_conditions_2 = (df['net_equity'] < 0)
    
    # The final target: 1 if either high-risk condition is met, 0 otherwise
    df['risk_target'] = np.where(high_risk_conditions_1 | high_risk_conditions_2, 1, 0)
    
    # --- 4. Saving the Processed Dataset ---
    
    # Create the path if it doesn't exist
    output_path = 'data/processed'
    os.makedirs(output_path, exist_ok=True)
    
    file_path = os.path.join(output_path, 'processed_credit_data.csv')
    df.to_csv(file_path, index=False)
    
    print(f"Processed data saved to: {file_path}")
    
    # Return the DataFrame and the list of features to be used in the model
    model_features = ['current_ratio', 'debt_to_asset_ratio', 'asset_turnover', 'payment_delay_days', 'equity_to_asset_ratio']
    
    return df, model_features

if __name__ == '__main__':
    # This block is executed if you run the script directly for testing
    df_processed, features = generate_and_save_data()
    print("\nHead of Processed Dataset:")
    print(df_processed[['company_id', 'current_ratio', 'debt_to_asset_ratio', 'asset_turnover', 'risk_target']].head())
    print("\nTarget Variable (Risk) Count:")
    print(df_processed['risk_target'].value_counts())
    print(f"\nFeatures for ML: {features}")