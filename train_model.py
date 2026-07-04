"""
Train the self-employed mortgage risk model (POC).

Two-layer architecture, mirroring real lending stacks:
  Layer 1 - HARD POLICY RULES (before any ML):
      Fraud_Risk_Score <= 50 -> instant DENY. Derived from the
      historical data: every past DENY had fraud score <= 50.
  Layer 2 - ML RISK MODEL:
      XGBoost learns Probability of Default (%) from 5,000 historical
      files, then PD is mapped to the 5 decision tiers defined in the
      underwriting framework workbook:
          PD < 3%   APPROVE
          3 - 5%    APPROVE_WITH_CONDITIONS
          5 - 7%    MANUAL_REVIEW
          7 - 10%   SUSPEND
          > 10%     DENY
Explainability: SHAP values per applicant -> plain-English reason codes.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
import joblib

RANDOM_STATE = 42
FEATURES = [
    "Qualifying_Income", "Income_Stability_Score", "Credit_Score",
    "DTI_Ratio_%", "Down_Payment_%", "Post_Close_Reserves_Months",
    "Fraud_Risk_Score",
]
FRAUD_DENY_THRESHOLD = 50.0

df = pd.read_csv("SYNTHETIC_SELF_EMPLOYED_BORROWERS_5000_1.csv")
X, y = df[FEATURES], df["Probability_of_Default_%"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

model = XGBRegressor(
    n_estimators=600, max_depth=4, learning_rate=0.05,
    subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE,
)
model.fit(X_tr, y_tr)

pred = model.predict(X_te)
r2 = r2_score(y_te, pred)
mae = mean_absolute_error(y_te, pred)
print(f"Test R2: {r2:.4f} | MAE: {mae:.3f} pd-points")

def pd_to_decision(p):
    if p < 3: return "APPROVE"
    if p < 5: return "APPROVE_WITH_CONDITIONS"
    if p < 7: return "MANUAL_REVIEW"
    if p < 10: return "SUSPEND"
    return "DENY"

# Full-pipeline agreement with historical decisions (rules + model)
full_pred_pd = model.predict(X)
pipe_decision = np.where(
    df["Fraud_Risk_Score"] <= FRAUD_DENY_THRESHOLD, "DENY",
    [pd_to_decision(p) for p in full_pred_pd],
)
agreement = (pipe_decision == df["Approval_Decision"]).mean()
print(f"Decision agreement with 5,000 historical files: {agreement:.1%}")

gain = model.get_booster().get_score(importance_type="gain")
tg = sum(gain.values())
learned = {f: round(100 * gain.get(f, 0) / tg, 1) for f in FEATURES}
print("Learned importance (%):", learned)

joblib.dump(model, "./pd_model.joblib")
meta = {
    "features": FEATURES,
    "fraud_deny_threshold": FRAUD_DENY_THRESHOLD,
    "test_r2": round(float(r2), 4),
    "test_mae_pd_points": round(float(mae), 3),
    "decision_agreement": round(float(agreement), 4),
    "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    "learned_importance_pct": learned,
    "stated_weights_pct": {
        "Qualifying_Income": 25, "Income_Stability_Score": 15,
        "Credit_Score": 20, "DTI_Ratio_%": 15, "Down_Payment_%": 10,
        "Post_Close_Reserves_Months": 8, "Fraud_Risk_Score": 7,
    },
    "healthy_baseline": {f: round(float(df[f].median()), 2) for f in FEATURES},
}
with open("./model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Artifacts saved.")
