import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ------------------------------------------------------------------
# Section 1 — Introduction
# ------------------------------------------------------------------
md("""# Section 1 — Employee Attrition Prediction for HR

## Business Problem
Employee turnover is one of the most expensive problems an organization faces — replacing a
trained employee can cost up to ~200% of their annual salary once recruitment, onboarding, and
lost productivity are accounted for. HR teams need a way to move from reactive, gut-feeling
management to **proactive, data-driven People Analytics**.

## Objective
This notebook builds a machine learning system that:
1. Predicts **which employees are at risk of leaving** (Attrition = Yes / No).
2. Identifies **why** they are likely to leave, using EDA and model-derived feature importance.
3. Produces an **at-risk employee watch list** and **department-level risk breakdown** that HR
   can act on.

## Dataset
This project uses the **IBM HR Analytics Employee Attrition & Performance** dataset
(1,470 employee records, 35 columns), sourced from a public IBM/Kaggle release
(`data/employee_data.csv`). Its columns match the specification exactly (Age, Department,
DistanceFromHome, EducationField, JobSatisfaction, MonthlyIncome, NumCompaniesWorked,
YearsAtCompany, OverTime, JobRole, YearsSinceLastPromotion, Attrition, etc.).

## Target Variable
**Attrition** — binary: `Yes` (employee leaves) / `No` (employee stays). Converted to `1`/`0`
for modeling, while an `Attrition_Label` column keeps the original Yes/No for reporting.
""")

# ------------------------------------------------------------------
# Section 2 — Data Loading
# ------------------------------------------------------------------
md("## Section 2 — Data Loading")
code("""import sys
sys.path.append('../src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay
)

from preprocessing import (
    load_raw_data, clean_data, encode_target, get_feature_lists,
    build_preprocessor, split_data, RANDOM_STATE
)
from utils import categorize_risk, attrition_rate

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100

# Data path is kept as a simple, editable constant so it can be swapped
# for a different HR export without touching the rest of the notebook.
DATA_PATH = "../data/employee_data.csv"

df_raw = load_raw_data(DATA_PATH)
df_raw.head()
""")

# ------------------------------------------------------------------
# Section 3 — Data Understanding
# ------------------------------------------------------------------
md("## Section 3 — Data Understanding")
code("""print("Shape:", df_raw.shape)
df_raw.info()
""")
code("""df_raw.describe(include='all').T
""")
code("""print("Missing values per column:")
print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0] if df_raw.isnull().sum().sum() > 0 else "No missing values found.")
print()
print("Duplicate rows:", df_raw.duplicated().sum())
print()
print("Target distribution (Attrition):")
print(df_raw['Attrition'].value_counts())
print(df_raw['Attrition'].value_counts(normalize=True).round(4) * 100, "%")
""")
md("""**Observation:** The dataset has no missing values and no duplicate rows, so no imputation or
row-level deduplication is required. The target is imbalanced — roughly 16% of employees have
`Attrition = Yes`. This imbalance is handled later via stratified splitting and
`class_weight="balanced"`, and accuracy alone will **not** be used to judge model quality.""")

# ------------------------------------------------------------------
# Section 4 — Data Cleaning
# ------------------------------------------------------------------
md("""## Section 4 — Data Cleaning

We drop columns that carry no predictive signal:
- `EmployeeNumber` — a unique identifier, not a feature.
- `EmployeeCount`, `StandardHours` — constant across all rows.
- `Over18` — constant (all employees are over 18 in this dataset).

We deliberately **do not** remove statistical outliers (e.g. very high `MonthlyIncome` or very
long `YearsAtCompany`) — these can represent legitimate senior employees and removing them would
bias the analysis.""")
code("""constant_cols = [c for c in df_raw.columns if df_raw[c].nunique() == 1]
print("Constant columns detected:", constant_cols)

df = clean_data(df_raw)
df = encode_target(df)
print("Shape after cleaning:", df.shape)
df[['Attrition', 'Attrition_Label']].head()
""")

# ------------------------------------------------------------------
# Section 5 — Encoding & Preprocessing
# ------------------------------------------------------------------
md("""## Section 5 — Encoding & Preprocessing

- **Nominal categorical features** (`BusinessTravel`, `Department`, `EducationField`, `Gender`,
  `JobRole`, `MaritalStatus`, `OverTime`) are One-Hot Encoded — they have no inherent order.
- **Ordinal survey-style features** (`Education`, `EnvironmentSatisfaction`, `JobInvolvement`,
  `JobSatisfaction`, `PerformanceRating`, `RelationshipSatisfaction`, `WorkLifeBalance`,
  `StockOptionLevel`) are already stored in this dataset as ordered integers (e.g. 1=Low …
  4=High), so they are used directly as numeric/ordinal features without re-encoding.
- **Numeric features** (`Age`, `MonthlyIncome`, `DistanceFromHome`, tenure fields, etc.) are
  scaled with `StandardScaler` for Logistic Regression (Random Forest does not require scaling).

All of this is implemented inside a single `ColumnTransformer`, fitted only on the training
split via a `Pipeline`, so there is no leakage from the test set into preprocessing.""")
code("""numeric_features, nominal_features = get_feature_lists(df)
print(f"Numeric features ({len(numeric_features)}):\\n{numeric_features}\\n")
print(f"Nominal (one-hot) features ({len(nominal_features)}):\\n{nominal_features}")
""")

# ------------------------------------------------------------------
# Section 6 — EDA
# ------------------------------------------------------------------
md("## Section 6 — Exploratory Data Analysis")

md("### 6.1 Overall Attrition Distribution")
code("""fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x='Attrition_Label', order=['No', 'Yes'], palette=['#4C72B0', '#C44E52'], ax=ax)
ax.set_title('Employee Attrition Distribution')
ax.set_xlabel('Attrition')
ax.set_ylabel('Number of Employees')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_distribution.png', dpi=150)
plt.show()

rate = df['Attrition'].mean() * 100
print(f"Overall attrition rate: {rate:.2f}%")
""")
md("""**What was analyzed:** The overall split between employees who stayed and those who left.
**Pattern observed:** About 1 in 6 employees (~16%) left the company in this dataset.
**Why it matters for HR:** This confirms the target is imbalanced, so evaluation must rely on
precision/recall/ROC-AUC rather than accuracy alone, and it sets a baseline against which
department- and role-level attrition rates can be compared.""")

md("### 6.2 Attrition by Overtime")
code("""fig, ax = plt.subplots(figsize=(5, 4))
overtime_rate = attrition_rate(df, 'OverTime')
sns.barplot(x=overtime_rate.index, y=overtime_rate['Attrition_Rate'], palette=['#55A868', '#C44E52'], ax=ax)
ax.set_title('Attrition Rate by Overtime Status')
ax.set_ylabel('Attrition Rate')
ax.set_xlabel('Works Overtime')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_overtime.png', dpi=150)
plt.show()
print(overtime_rate)
""")
md("""**What was analyzed:** Attrition rate split by whether the employee regularly works overtime.
**Pattern observed:** Employees who work overtime leave at a noticeably higher rate than those
who do not. **Why it matters for HR:** This suggests workload and work-life balance may be
important areas for intervention. This is an *association*, not proof that overtime directly
causes attrition — other correlated factors (e.g. role, workload) may also be at play.""")

md("### 6.3 Attrition by Job Role")
code("""fig, ax = plt.subplots(figsize=(9, 5))
role_rate = attrition_rate(df, 'JobRole')
sns.barplot(x=role_rate['Attrition_Rate'], y=role_rate.index, palette='rocket', ax=ax)
ax.set_title('Attrition Rate by Job Role')
ax.set_xlabel('Attrition Rate')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_jobrole.png', dpi=150)
plt.show()
print(role_rate)
""")
md("""**What was analyzed:** Attrition rate for each job role.
**Pattern observed:** Some roles (e.g. Sales Representatives, Laboratory Technicians) show
attrition rates well above the company average, while others are far more stable.
**Why it matters for HR:** Role-specific retention strategies (workload review, career pathing,
compensation benchmarking) may be more effective than a one-size-fits-all policy.""")

md("### 6.4 Monthly Income vs Attrition")
code("""fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x='Attrition_Label', y='MonthlyIncome', order=['No', 'Yes'], palette=['#4C72B0', '#C44E52'], ax=ax)
ax.set_title('Monthly Income by Attrition Status')
ax.set_xlabel('Attrition')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_income.png', dpi=150)
plt.show()

print(df.groupby('Attrition_Label')['MonthlyIncome'].median())
""")
md("""**What was analyzed:** The distribution of monthly income for employees who stayed vs. left.
**Pattern observed:** Employees who left tend to have a lower median monthly income than those
who stayed. **Why it matters for HR:** This points toward compensation as a retention lever,
particularly for lower-income roles, though income is correlated with tenure and job level, so
it should be interpreted alongside those factors rather than in isolation.""")

md("### 6.5 Age vs Attrition")
code("""fig, ax = plt.subplots(figsize=(6, 4))
sns.kdeplot(data=df, x='Age', hue='Attrition_Label', fill=True, common_norm=False, alpha=0.4, ax=ax)
ax.set_title('Age Distribution by Attrition Status')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_age.png', dpi=150)
plt.show()

print(df.groupby('Attrition_Label')['Age'].median())
""")
md("""**What was analyzed:** Age distribution split by attrition status.
**Pattern observed:** Employees who leave skew noticeably younger than those who stay.
**Why it matters for HR:** Early-career employees may need stronger onboarding, mentorship, and
career-growth programs to improve retention in their first few years.""")

md("### 6.6 Job Satisfaction vs Attrition")
code("""fig, ax = plt.subplots(figsize=(6, 4))
satisfaction_rate = attrition_rate(df, 'JobSatisfaction')
sns.barplot(x=satisfaction_rate.index, y=satisfaction_rate['Attrition_Rate'], palette='flare', ax=ax)
ax.set_title('Attrition Rate by Job Satisfaction Level (1=Low, 4=High)')
ax.set_xlabel('Job Satisfaction')
ax.set_ylabel('Attrition Rate')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_satisfaction.png', dpi=150)
plt.show()
print(satisfaction_rate)
""")
md("""**What was analyzed:** Attrition rate across job satisfaction levels (1=Low … 4=High).
**Pattern observed:** Attrition rate generally decreases as job satisfaction increases, with the
lowest satisfaction band showing the highest attrition.
**Why it matters for HR:** This supports investing in initiatives that improve day-to-day job
satisfaction (manager quality, role fit, recognition) as a retention lever.""")

md("### 6.7 Tenure Factors: Years at Company, Since Last Promotion, In Current Role")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['YearsAtCompany', 'YearsSinceLastPromotion', 'YearsInCurrentRole']):
    sns.boxplot(data=df, x='Attrition_Label', y=col, order=['No', 'Yes'], palette=['#4C72B0', '#C44E52'], ax=ax)
    ax.set_title(col)
    ax.set_xlabel('Attrition')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_tenure.png', dpi=150)
plt.show()

df.groupby('Attrition_Label')[['YearsAtCompany', 'YearsSinceLastPromotion', 'YearsInCurrentRole']].median()
""")
md("""**What was analyzed:** Tenure-related fields split by attrition.
**Pattern observed:** Employees who leave tend to have fewer years at the company and less time
in their current role, suggesting attrition risk is concentrated earlier in the employee
lifecycle rather than being driven primarily by long promotion gaps.
**Why it matters for HR:** Retention programs may benefit from focusing extra attention on
newer employees during their first few years.""")

md("### 6.8 Attrition by Department")
code("""fig, ax = plt.subplots(figsize=(6, 4))
dept_rate = attrition_rate(df, 'Department')
sns.barplot(x=dept_rate.index, y=dept_rate['Attrition_Rate'], palette='crest', ax=ax)
ax.set_title('Attrition Rate by Department')
ax.set_ylabel('Attrition Rate')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_department.png', dpi=150)
plt.show()
print(dept_rate)
""")
md("""**What was analyzed:** Attrition rate compared across departments.
**Pattern observed:** Sales shows the highest attrition rate, followed by Human Resources, with
Research & Development the most stable. **Why it matters for HR:** Department leaders in
higher-attrition areas may need targeted retention reviews (workload, compensation benchmarking,
career paths) — this is explored further in Section 15.""")

md("### 6.9 Distance From Home vs Attrition")
code("""fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x='Attrition_Label', y='DistanceFromHome', order=['No', 'Yes'], palette=['#4C72B0', '#C44E52'], ax=ax)
ax.set_title('Distance From Home by Attrition Status')
plt.tight_layout()
plt.savefig('../outputs/figures/attrition_by_distance.png', dpi=150)
plt.show()
print(df.groupby('Attrition_Label')['DistanceFromHome'].median())
""")
md("""**What was analyzed:** Whether commute distance relates to attrition.
**Pattern observed:** Employees who leave tend to live slightly farther from work on median, but
the distributions overlap substantially — this is a much weaker signal than overtime, income,
age, or tenure. **Why it matters for HR:** Commute distance alone is unlikely to be a primary
retention lever, though it may compound with other stressors like overtime.""")

md("### 6.10 Correlation Heatmap (Numeric Features)")
code("""corr_cols = numeric_features + ['Attrition']
corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(corr, cmap='coolwarm', center=0, annot=False, ax=ax)
ax.set_title('Correlation Heatmap — Numeric Features & Attrition')
plt.tight_layout()
plt.savefig('../outputs/figures/correlation_heatmap.png', dpi=150)
plt.show()

print("Top numeric correlations with Attrition:")
print(corr['Attrition'].drop('Attrition').abs().sort_values(ascending=False).head(10))
""")
md("""**What was analyzed:** Linear correlation between all numeric features and the Attrition
target. **Pattern observed:** No single numeric feature is very strongly correlated with
Attrition in isolation (correlations are modest), which is typical for HR attrition data —
attrition tends to be driven by a *combination* of factors rather than one dominant variable.
**Why it matters for HR:** This motivates using a multivariate model (Logistic Regression /
Random Forest) rather than a single-metric rule to flag at-risk employees.""")

md("### 6.11 Additional EDA — Business Travel & Work-Life Balance")
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

bt_rate = attrition_rate(df, 'BusinessTravel')
sns.barplot(x=bt_rate.index, y=bt_rate['Attrition_Rate'], palette='mako', ax=axes[0])
axes[0].set_title('Attrition Rate by Business Travel')
axes[0].tick_params(axis='x', rotation=20)

wlb_rate = attrition_rate(df, 'WorkLifeBalance')
sns.barplot(x=wlb_rate.index, y=wlb_rate['Attrition_Rate'], palette='mako', ax=axes[1])
axes[1].set_title('Attrition Rate by Work-Life Balance (1=Low, 4=High)')

plt.tight_layout()
plt.savefig('../outputs/figures/attrition_travel_wlb.png', dpi=150)
plt.show()

print(bt_rate)
print()
print(wlb_rate)
""")
md("""**What was analyzed:** Attrition rate by business travel frequency and self-reported
work-life balance. **Pattern observed:** Employees who travel frequently show higher attrition
than those who rarely travel, and employees reporting the lowest work-life balance tend to leave
at a higher rate. **Why it matters for HR:** Both patterns reinforce the workload/overtime
finding — travel and work-life balance are related levers HR can review together.""")

# ------------------------------------------------------------------
# Section 7 — Feature Preparation
# ------------------------------------------------------------------
md("## Section 7 — Feature Preparation")
code("""X = df[numeric_features + nominal_features]
y = df['Attrition']

print("X shape:", X.shape)
print("y distribution:\\n", y.value_counts(normalize=True).round(4))
""")

# ------------------------------------------------------------------
# Section 8 — Train/Test Split
# ------------------------------------------------------------------
md("""## Section 8 — Train/Test Split

An 80/20 stratified split is used so that the ~16% attrition rate is preserved in both the
training and test sets. A fixed `random_state` keeps results reproducible.""")
code("""X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=RANDOM_STATE)

print("Train shape:", X_train.shape, " Test shape:", X_test.shape)
print("Train attrition rate:", y_train.mean().round(4))
print("Test attrition rate:", y_test.mean().round(4))
""")

# ------------------------------------------------------------------
# Section 9 — Model Training
# ------------------------------------------------------------------
md("""## Section 9 — Model Training

### Model 1 — Logistic Regression (interpretable baseline)
Numeric features are standardized; `class_weight="balanced"` compensates for the class
imbalance without resampling. All preprocessing is fit only on the training data, inside the
`Pipeline`, to avoid leakage.""")
code("""log_reg_preprocessor = build_preprocessor(numeric_features, nominal_features, scale_numeric=True)

log_reg_pipeline = Pipeline(steps=[
    ('preprocessor', log_reg_preprocessor),
    ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE))
])

log_reg_pipeline.fit(X_train, y_train)
print("Logistic Regression pipeline trained.")
""")
md("""### Model 2 — Random Forest
Captures non-linear relationships and feature interactions. Sensible, moderate hyperparameters
are used (300 trees, max depth 8, min samples per leaf 3) rather than exhaustive tuning, to keep
the model both strong and reasonably interpretable via feature importance.""")
code("""rf_preprocessor = build_preprocessor(numeric_features, nominal_features, scale_numeric=False)

rf_pipeline = Pipeline(steps=[
    ('preprocessor', rf_preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)
print("Random Forest pipeline trained.")
""")

# ------------------------------------------------------------------
# Section 10 — Evaluation
# ------------------------------------------------------------------
md("""## Section 10 — Model Evaluation

All metrics below are computed **exclusively on the held-out test set** (never on training
data), so they reflect genuine generalization performance rather than memorization.""")
code("""def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba),
    }
    return metrics, y_pred, y_proba

lr_metrics, lr_pred, lr_proba = evaluate('Logistic Regression', log_reg_pipeline, X_test, y_test)
rf_metrics, rf_pred, rf_proba = evaluate('Random Forest', rf_pipeline, X_test, y_test)

print("Logistic Regression:", lr_metrics)
print("Random Forest:", rf_metrics)
""")
code("""fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, y_pred) in zip(axes, [('Logistic Regression', lr_pred), ('Random Forest', rf_pred)]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
    ax.set_title(f'Confusion Matrix — {name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('../outputs/figures/confusion_matrices.png', dpi=150)
plt.show()
""")
code("""print("Classification Report — Logistic Regression\\n")
print(classification_report(y_test, lr_pred, target_names=['No', 'Yes']))
print("Classification Report — Random Forest\\n")
print(classification_report(y_test, rf_pred, target_names=['No', 'Yes']))
""")
md("""**Interpreting Recall for `Attrition = Yes`:** Because this is an HR risk-identification
problem, missing an at-risk employee (a false negative) is costlier than flagging a stable
employee for review (a false positive). A model with slightly lower overall accuracy but higher
Recall on the `Yes` class is often more useful in practice, because it surfaces more employees
who are genuinely at risk of leaving — even if that means a somewhat higher rate of false
alarms. This is why Recall on `Attrition = Yes`, not just Accuracy, is emphasized when comparing
models below.""")

code("""fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, lr_proba, name='Logistic Regression', ax=ax)
RocCurveDisplay.from_predictions(y_test, rf_proba, name='Random Forest', ax=ax)
ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
ax.set_title('ROC Curve Comparison')
plt.tight_layout()
plt.savefig('../outputs/figures/roc_curves.png', dpi=150)
plt.show()
""")

# ------------------------------------------------------------------
# Section 11 — Model Comparison
# ------------------------------------------------------------------
md("""## Section 11 — Model Comparison

The table below uses the **actual calculated test-set metrics** from Section 10 — nothing here
is manually invented.""")
code("""comparison_df = pd.DataFrame([lr_metrics, rf_metrics]).set_index('Model').round(4)
comparison_df.to_csv('../outputs/metrics/model_comparison.csv')
comparison_df
""")
code("""if rf_metrics['Recall'] >= lr_metrics['Recall']:
    FINAL_MODEL_NAME, final_pipeline, final_metrics = 'Random Forest', rf_pipeline, rf_metrics
else:
    FINAL_MODEL_NAME, final_pipeline, final_metrics = 'Logistic Regression', log_reg_pipeline, lr_metrics

print(f"Final model selected: {FINAL_MODEL_NAME}")
print("Rationale: selected for higher Recall on Attrition=Yes (the business priority), not simply the highest accuracy.")
print(final_metrics)
""")

# ------------------------------------------------------------------
# Section 12 — Feature Importance
# ------------------------------------------------------------------
md("""## Section 12 — Feature Importance

Feature importance is derived directly from the trained models — no assumptions are made in
advance about which features will matter most.""")
code("""rf_feature_names = rf_pipeline.named_steps['preprocessor'].get_feature_names_out()
rf_importances = rf_pipeline.named_steps['classifier'].feature_importances_

rf_importance_df = (pd.DataFrame({'feature': rf_feature_names, 'importance': rf_importances})
                     .sort_values('importance', ascending=False).reset_index(drop=True))
rf_importance_df.to_csv('../outputs/metrics/rf_feature_importance.csv', index=False)

fig, ax = plt.subplots(figsize=(8, 8))
top15 = rf_importance_df.head(15)
sns.barplot(x='importance', y='feature', data=top15, palette='viridis', ax=ax)
ax.set_title('Random Forest — Top 15 Feature Importances')
plt.tight_layout()
plt.savefig('../outputs/figures/feature_importance_rf.png', dpi=150)
plt.show()

rf_importance_df.head(15)
""")
code("""lr_feature_names = log_reg_pipeline.named_steps['preprocessor'].get_feature_names_out()
lr_coefs = log_reg_pipeline.named_steps['classifier'].coef_[0]

lr_coef_df = (pd.DataFrame({'feature': lr_feature_names, 'coefficient': lr_coefs})
              .assign(abs_coefficient=lambda d: d['coefficient'].abs())
              .sort_values('abs_coefficient', ascending=False).reset_index(drop=True))
lr_coef_df.to_csv('../outputs/metrics/lr_coefficients.csv', index=False)

print("Logistic Regression — Top 15 |coefficients| (positive = increases predicted attrition risk):")
lr_coef_df.head(15)
""")
code("""TOP3_DRIVERS = rf_importance_df.head(3)['feature'].tolist()
print("TOP 3 DRIVERS OF ATTRITION (Random Forest importance, actual model output):")
for i, feat in enumerate(TOP3_DRIVERS, 1):
    print(f"  {i}. {feat}")
""")
md("""**Predictive importance vs. causal influence:** These features are the ones the model finds
most useful for *distinguishing* employees who leave from those who stay. This does **not**
prove that, for example, lower income *causes* attrition — it may be correlated with job level,
tenure, or role in ways the model picks up on. These results should be read as "strongly
associated with elevated attrition risk," and used to guide further HR investigation rather than
as proof of a causal mechanism.""")

# ------------------------------------------------------------------
# Section 13 — Risk Prediction
# ------------------------------------------------------------------
md("""## Section 13 — Employee Risk Profiling

Every employee in the dataset is scored with the final selected model to produce an attrition
probability, which is then mapped to a risk category. **Thresholds are a project-level design
choice for this dataset, not a universal scientific standard**, and can be tuned by HR based on
capacity to act on flagged employees:

- **High risk:** probability ≥ 0.60
- **Medium risk:** 0.30 ≤ probability < 0.60
- **Low risk:** probability < 0.30""")
code("""full_proba = final_pipeline.predict_proba(X)[:, 1]

risk_df = df.copy()
risk_df['Attrition_Probability'] = full_proba
risk_df['Risk_Category'] = risk_df['Attrition_Probability'].apply(categorize_risk)

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=risk_df, x='Risk_Category', order=['Low', 'Medium', 'High'], palette=['#55A868', '#DD8452', '#C44E52'], ax=ax)
ax.set_title('Employee Risk Category Distribution')
plt.tight_layout()
plt.savefig('../outputs/figures/risk_category_distribution.png', dpi=150)
plt.show()

risk_df['Risk_Category'].value_counts()
""")
code("""watchlist_cols = ['Department', 'JobRole', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany',
                   'Attrition_Probability', 'Risk_Category']

watchlist = (risk_df[risk_df['Risk_Category'].isin(['High', 'Medium'])][watchlist_cols]
             .sort_values('Attrition_Probability', ascending=False)
             .reset_index(drop=True))

watchlist.to_csv('../outputs/predictions/at_risk_watchlist.csv', index=False)
print(f"At-risk watch list size: {len(watchlist)} employees (Medium + High risk)")
watchlist.head(15)
""")

# ------------------------------------------------------------------
# Section 14 — HR Insights
# ------------------------------------------------------------------
md("""## Section 14 — HR Insights

Translating the modeling results (Sections 6, 12, 13) into practical HR actions. These
recommendations are grounded in the actual EDA and feature importance results above, not
generic best practices:

- **Overtime** is among the top predictors and shows a clearly higher attrition rate in EDA →
  HR should review workload distribution, staffing levels, and overtime frequency, especially in
  higher-attrition roles like Sales.
- **MonthlyIncome / JobLevel** rank highly → HR should benchmark compensation competitiveness,
  particularly for lower-paid, early-career roles.
- **Age / TotalWorkingYears / YearsAtCompany** are strong predictors, and EDA shows attrition
  concentrated among younger, newer employees → HR should strengthen onboarding, mentorship, and
  early-career development programs.
- **BusinessTravel** and **WorkLifeBalance** are associated with elevated attrition → HR should
  evaluate travel policies and workload/flexibility for frequently-traveling roles.
- **JobSatisfaction** shows a clear negative relationship with attrition → regular pulse surveys
  and manager training on engagement may help address this before employees decide to leave.""")

# ------------------------------------------------------------------
# Section 15 — Department-Level Risk Analysis
# ------------------------------------------------------------------
md("## Section 15 — Department-Level Risk Analysis")
code("""dept_summary = (risk_df.groupby('Department')
                 .agg(Employees=('Attrition', 'count'),
                      Attrition_Rate=('Attrition', 'mean'),
                      Average_Risk=('Attrition_Probability', 'mean'))
                 .round(4)
                 .sort_values('Attrition_Rate', ascending=False))

dept_summary.to_csv('../outputs/metrics/department_risk.csv')
dept_summary
""")
md("""**Findings in business-friendly terms:** Sales has both the highest observed attrition rate
and the highest average model-predicted risk, followed by Human Resources; Research &
Development is comparatively the most stable department in this dataset. This aligns with the
Job Role finding in Section 6.3 (Sales Representatives showing elevated attrition) and suggests
Sales leadership is the most urgent candidate for a targeted retention review.""")

# ------------------------------------------------------------------
# Section 16 — Model Persistence
# ------------------------------------------------------------------
md("""## Model Persistence

The complete preprocessing + model `Pipeline` is saved with `joblib`, along with metadata
(feature lists, risk thresholds, top drivers, final metrics) needed for inference. This mirrors
`src/train.py`, which reproduces the same pipeline as a standalone script.""")
code("""import json, os
os.makedirs('../models', exist_ok=True)

joblib.dump(final_pipeline, '../models/attrition_model.joblib')

metadata = {
    'final_model_name': FINAL_MODEL_NAME,
    'numeric_features': numeric_features,
    'nominal_features': nominal_features,
    'risk_thresholds': {'low': 0.30, 'medium': 0.60},
    'top3_drivers': TOP3_DRIVERS,
    'test_set_size': len(X_test),
    'train_set_size': len(X_train),
    'final_model_metrics': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in final_metrics.items()},
}
joblib.dump(metadata, '../models/model_metadata.joblib')
with open('../models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("Model and metadata saved to ../models/")
print(json.dumps(metadata, indent=2))
""")

# ------------------------------------------------------------------
# Prediction function demo
# ------------------------------------------------------------------
md("""## Prediction Function Demo

`src/predict.py` exposes a reusable `predict_attrition()` function that loads this saved
pipeline and scores a new employee record. Demonstrated here on one hypothetical employee.""")
code("""from predict import predict_attrition

sample_employee = {
    'Age': 29, 'DailyRate': 700, 'DistanceFromHome': 15, 'Education': 3,
    'EnvironmentSatisfaction': 2, 'HourlyRate': 55, 'JobInvolvement': 2, 'JobLevel': 1,
    'JobSatisfaction': 2, 'MonthlyIncome': 2800, 'MonthlyRate': 12000, 'NumCompaniesWorked': 3,
    'PercentSalaryHike': 12, 'PerformanceRating': 3, 'RelationshipSatisfaction': 2,
    'StockOptionLevel': 0, 'TotalWorkingYears': 5, 'TrainingTimesLastYear': 1,
    'WorkLifeBalance': 2, 'YearsAtCompany': 2, 'YearsInCurrentRole': 2,
    'YearsSinceLastPromotion': 0, 'YearsWithCurrManager': 1,
    'BusinessTravel': 'Travel_Frequently', 'Department': 'Sales', 'EducationField': 'Marketing',
    'Gender': 'Male', 'JobRole': 'Sales Representative', 'MaritalStatus': 'Single', 'OverTime': 'Yes',
}

result = predict_attrition(sample_employee, model=final_pipeline)
for k, v in result.items():
    print(f"{k}: {v}")
""")

# ------------------------------------------------------------------
# Section 17 — Conclusion
# ------------------------------------------------------------------
md("""## Section 17 — Conclusion

This project built an end-to-end Employee Attrition Prediction system on real HR workforce data:

- **Who is likely to leave?** Answered via per-employee attrition probability and Low/Medium/High
  risk categories (Section 13), producing an actionable at-risk watch list.
- **Why are they leaving?** Answered through EDA (Section 6) and model-derived feature
  importance (Section 12) — overtime, compensation/job level, tenure, and age emerged as
  consistent themes, with the exact Top 3 drivers reported directly from the trained model.
- **Which departments are highest risk?** Answered in Section 15's department-level breakdown.
- **What can HR do?** Concrete, evidence-based recommendations are given in Section 14.

**Business value:** Rather than reacting after an employee resigns, HR can now proactively
review the highest-risk employees and departments, and target interventions (compensation
review, workload management, career development) where the data shows they are likely to have
the most impact.

**Limitations:** The model identifies statistical association, not proof of causation; the
dataset reflects one snapshot in time and one organization's historical patterns, and predictions
should support — not replace — HR judgment. See the README for a full discussion of limitations
and future improvements (SHAP-based explainability, cross-validation, periodic retraining, HRIS
integration).
""")

nb['cells'] = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

with open('employee_attrition_analysis.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook built with {len(cells)} cells.")