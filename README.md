# Tenant-areas-risk-model
A machine learning pipeline that predicts which tenants are likely to fall into rent arrears within 12 months, using payment history, lease terms and tenant profile. Built to give property teams a prioritised, actionable collections worklist instead of reacting to debt after the fact.

🎯 Problem Statement

Rent arrears are one of the biggest operational and cash-flow risks in residential property management. By the time a tenant reaches 2+ months in arrears, recovery is slow and costly. If we can flag at-risk tenants early, the collections team can intervene with payment plans, reminders, or restructuring — before the debt compounds.
Goal: Build a calibrated, interpretable classifier that scores every active lease monthly and returns a risk band + recommended action, optimised for recall on the arrears class (missing a future defaulter is costlier than a false alarm).

📂 Dataset
File: `tenant_arrears.csv` — 1,200 lease records from a South African residential portfolio.
Class balance: 27.2% arrears / 72.8% paid (moderate imbalance).
> ⚠️ This dataset is synthetic for pipeline development and validation. To use with real data, replace `tenant_arrears.csv` with a live export from your property-management system using the same schema, and re-populate `default_next_12m` from actual arrears records.
> 
🛠️ Methodology
1.	Feature Engineering
Feature	Logic
arrears_to_rent	current_arrears_zar ÷ monthly_rent_zar` — relative burden
payment_stress_score	2 × first_payment_late + late_payments_12m + partial_payments_12m
lease_age_bucket	Binned tenure: new (≤6m), early (7–18m), stable (19–36m), long (>36m)
rent_burden_high	1 if rent > 40% of income
high_vacancy_area	1 if area vacancy rate > 10%

2. Preprocessing 
- Numeric: median imputation → standard scaling
- Categorical: most-frequent imputation → one-hot encoding
- Fully reproducible; no manual preprocessing needed when scoring new data

3. Class Imbalance Handling
- SMOTE oversampling inside the `imblearn` pipeline (applied only to training folds — no leakage)
- `class_weight= "balanced"` on both models
4. Models Compared
Model	Configuration
Logistic Regression	C=1.0`, `class_weight="balanced"`, max_iter=2000
Random Forest	500 trees, `min_samples_leaf=3`, `balanced_subsample

5. Evaluation Strategy
- Stratified 80/20 train-test split
- 5-fold stratified cross-validation (model selection criterion)
- ROC-AUC and PR-AUC (accuracy is misleading under imbalance)
- Brier score before and after isotonic calibration
- Threshold tuning to maximise F1 subject to recall ≥ 0.70
- Permutation importance for model-agnostic feature attribution
📊 Results
Test-set performance
Model	 ROC-AUC	| PR-AUC	Brier (raw)
Logistic Regression	0.809	0.605	0.179
Random Forest	0.789	0.612	0.158

Cross-validation (5-fold)
Model	ROC-AUC
Logistic Regression	0.735 ± 0.030
Random Forest	0.718 ± 0.043

Selected model: Logistic Regression (highest CV ROC-AUC, most interpretable).
Calibration
Isotonic calibration improved Brier from 0.179 → 0.153 — probabilities are now directly actionable for collections.
Screening operating point
At threshold 0.236 (recall ≥ 0.70 on arrears):

 Class 	 Precision 	 Recall 	 F1
Paid (0)	 0.904 	0.703 	0.791 
Arrears (1)	0.500	0.800	0.615

The model catches 80% of future defaulters— exactly what an early-warning system needs.
 Top predictors (permutation importance)
1. `payment_stress_score` — composite of lateness signals
2. `late_payments_12m`
3. `first_payment_late`
4. `current_arrears_zar` / `arrears_to_rent`
5. `has_debit_order` (protective)
6. `income_to_rent_ratio` (protective)
7. `lease_tenure_months` (protective)
8. `employment_status = Unemployed` (risk ↑)
9. `has_guarantor` (protective)
10. `area_vacancy_rate` (risk ↑)
These align with TPN / PayProp's published drivers of tenant payment behaviour — a key defensibility point for property stakeholders.

🎯 Collections Worklist — Operational Layer
The `score_tenants ()` function returns a risk band + recommended action per lease:
| Risk band	Probability	Recommended action
Critical	≥ 0.75	Immediate call + payment plan negotiation
High	0.50–0.75	Proactive SMS + follow-up within 48 hrs 
Medium	0.25–0.50	Monitor closely; weekly review
Low	< 0.25	Routine

