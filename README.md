# Digital Trade Bill Automation: Scalable Credit Risk Analysis

This project presents a robust, automated data science workflow designed to handle an example of Digital Trade Bill.

The goal is to automate the credit analysts, moving from manual assessment to a fully scalable Machine Learning solution that generates decisive, human-readable credit recommendations.

## The Challenge: Scaling Credit Decisions

With the implementation of the Digital Trade Bill regulation, financial institutions must process a massive, sudden influx of digitized receivables. The system requires an **automated, high-speed, and reliable risk assessment pipeline** to prevent operational collapse and maintain credit quality.

## The Automated Workflow: Task Sequence (3 → 1 → 4)

I selected three sequential tasks to automate the core credit assessment loop, ensuring the result is immediately actionable by human analysts:

| Step | Task (O*NET) | Description & Value |
| :--- | :--- | :--- |
| **T3** | Generate financial ratios. | **Feature Engineering:** Automatically calculates core financial metrics from raw balance sheet data. This replaces manual calculation, creating the model's input features. |
| **T1** | Analyze credit data and determine risk. | **Machine Learning Prediction:** Trains a Random Forest classifier to predict the **risk_target** (High/Low Risk) based on the T3 financial ratios. This replaces subjective, time-consuming human judgment. |
| **T4** | Prepare reports that include the degree of risk. | **Generative AI Summarization:** Uses a simulated Generative AI model to instantly translate the model's numerical risk score into a clear, concise, and justifiable "APPROVE/DENY" executive summary for the analyst. |

## Key Results & Model Performance

The model was trained on 5,000 synthetic company records to learn financial patterns leading to default.

### A. Visual Model Validation
To confirm the critical performance, the Confusion Matrix on the test set is highly revealing:

![graph](image.png)

This matrix visually validates the model's perfect performance on the minority class:

Zero False Negatives (FN = 0): The model made no errors in approving high-risk companies. This means the system successfully eliminated the risk of bad debt due to classification errors.

Zero False Positives (FP = 0): The model achieved perfect Precision in this subset, meaning no safe low-risk companies were incorrectly rejected.

This level of performance ensures the automated system can scale the processing of Digital Trade Bill while maintaining absolute security on credit quality.

### B. Automated Assessment Example (Task 4)

The automation delivers the following decision format directly to the credit analyst's queue:

> **HIGH RISK EXAMPLE (Output from `automated_credit_reports_FINAL.csv`):**
> RECOMMENDATION: DENY. The model indicated HIGH Risk (91% chance). Indebtedness is high (0.78) and the Short-Term Liquidity (0.90) is insufficient to cover immediate obligations. Unacceptable credit risk.