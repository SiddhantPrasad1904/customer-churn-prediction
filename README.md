# Customer Churn Prediction

A retention dashboard with held-out model evaluation, CSV batch scoring, a ranked outreach queue, and customer-level explanations.

## Run

Use Python 3.11–3.14. From this folder:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens on an offline synthetic demo. Select **IBM Telco** in the sidebar to download and train on the [IBM Telco sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). You can also download that CSV separately and use **Upload labeled CSV**.

## Demo walkthrough

1. Open **Model performance**. Change the threshold and compare precision, recall, and the confusion matrix.
2. Open **Outreach queue**. Pick a customer and inspect the largest positive and negative contributions.
3. Upload `sample_customers.csv` and download the ranked results.

Input columns are `customerID`, `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, `TechSupport`, and `PaymentMethod`. Training also requires `Churn` with Yes/No labels.

## Method

A stratified 75/25 split holds out evaluation customers. Median imputation, scaling, and categorical encoding are fitted inside the training pipeline. Logistic regression estimates churn probability without using the customer ID or label as features. Local explanations multiply each transformed feature by its learned coefficient and report the largest absolute contributions in log-odds units.

The threshold is an interactive decision setting. For a production estimate, choose it on validation data and measure it once on a separate test set. The demo uses a random split because the IBM table lacks a prediction snapshot date. Production use would need time-based validation and calibration against recent cohorts.
