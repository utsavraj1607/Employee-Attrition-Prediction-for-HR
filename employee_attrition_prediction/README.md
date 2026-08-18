# Employee Attrition Prediction for HR

## 1. Project Overview

Replacing a trained employee can cost up to ~200% of their annual salary once recruitment,
onboarding, and lost productivity are accounted for. This project moves HR from reactive,
gut-feeling management toward **People Analytics**: a machine learning system that predicts
which employees are likely to leave, explains why, and turns those findings into actionable
retention recommendations.

## 2. Business Problem

Employee turnover is expensive, disruptive, and often discovered too late — after an employee
has already resigned. This project answers four questions HR cares about:

1. **Who is likely to leave?**
2. **Why are they likely to leave?**
3. **Which departments carry the most risk?**
4. **What can HR do about it?**

## 3. Objectives

- Clean and preprocess real HR workforce data.
- Perform exploratory data analysis (EDA) tied to concrete HR questions (overtime, income,
  tenure, job satisfaction, department, etc.).
- Train and fairly compare two classification models (Logistic Regression, Random Forest).
- Evaluate models on a held-out test set, prioritizing **Recall on Attrition = Yes** over raw
  accuracy, since missing an at-risk employee is costlier than a false alarm.
- Identify the actual top drivers of attrition from the trained model — not assumed in advance.
- Build an employee risk-scoring system and an at-risk employee watch list.
- Translate results into HR insights, department-level risk analysis, and an executive report.

## 4. Dataset

This project uses the **IBM HR Analytics Employee Attrition & Performance** dataset
(1,470 employee records, 35 columns), stored at `data/employee_data.csv`. Its columns match the
project specification exactly (Age, Department, DistanceFromHome, EducationField,
JobSatisfaction, MonthlyIncome, NumCompaniesWorked, YearsAtCompany, OverTime, JobRole,
YearsSinceLastPromotion, Attrition, and more).

**Source / provenance:**
- **Publisher:** IBM (originally released via IBM Watson Analytics, ~2017)
- **Canonical distribution:** Kaggle — https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- **How it was obtained for this project:** No dataset was supplied, so the CSV was pulled from a public GitHub mirror of the Kaggle dataset
  (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). This is a widely re-hosted, well-known dataset; row
  count (1,470), column count (35), column names, and the overall attrition rate (16.1%) all
  match the dataset as documented on Kaggle and in numerous independent public analyses of it.
- **Important:** This dataset is **synthetic/fictional** — IBM created it to simulate realistic
  HR patterns without exposing real employee data. It is well-suited for building and
  demonstrating this kind of ML pipeline, but the specific findings (attrition rate, top
  drivers, department risk, etc.) describe patterns in this synthetic dataset, not any real
  company. For actual HR decision-making, replace it with your organization's real data (see
  below).

> **Using your own data:** Replace `data/employee_data.csv` with your organization's export
> (same or similar column names). If your column names differ, update the `NUMERIC_FEATURES` /
> `NOMINAL_FEATURES` lists in `src/preprocessing.py` accordingly, then re-run
> `src/train.py` and `reports/build_report.py`.

The dataset had **no missing values and no duplicate rows**, so no imputation or row-level
cleanup was required. The target is imbalanced: **16.1%** of employees have `Attrition = Yes`.

## 5. Technologies Used

- Python 3
- pandas, numpy — data handling
- matplotlib, seaborn — visualization
- scikit-learn — preprocessing pipelines, Logistic Regression, Random Forest, evaluation metrics
- joblib — model persistence
- reportlab — executive PDF report generation
- Jupyter Notebook — end-to-end analysis narrative

## 6. Project Workflow

```
Dataset → Data Understanding → Data Cleaning → Preprocessing → EDA → Train/Test Split
  → Logistic Regression → Random Forest → Model Evaluation → Model Comparison
  → Feature Importance → Attrition Probability → Risk Classification
  → At-Risk Employee Watch List → HR Insights → Recommendations → Executive HR Report
```

## 7. Exploratory Data Analysis (EDA)

The notebook (`notebooks/employee_attrition_analysis.ipynb`) investigates, with charts and
plain-language interpretation after each one:

- Overall attrition distribution
- Overtime vs. attrition
- Job role vs. attrition
- Monthly income vs. attrition
- Age vs. attrition
- Job satisfaction vs. attrition
- Tenure factors (years at company, since last promotion, in current role)
- Department vs. attrition
- Distance from home vs. attrition
- Correlation heatmap across numeric features
- Business travel and work-life balance vs. attrition

## 8. Machine Learning Models

| Model | Purpose |
|---|---|
| **Logistic Regression** | Interpretable baseline; coefficients show direction/strength of each feature's association with attrition. Numeric features scaled; `class_weight="balanced"`. |
| **Random Forest** | Captures non-linear relationships and feature interactions; used for the primary feature-importance ranking. `class_weight="balanced"`, moderate depth to control overfitting. |

Both are built as scikit-learn `Pipeline`s (`ColumnTransformer` + classifier), fit only on the
training split, to prevent data leakage.

## 9. Evaluation Metrics & Results

All metrics below are computed **on the held-out test set (20%, stratified split, random_state=42)**
— never on training data. These are the actual results from running this project's code on the
dataset in `data/employee_data.csv`; re-running with different data will change them.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7551 | 0.3563 | **0.6596** | 0.4627 | 0.8035 |
| Random Forest | 0.8333 | 0.4667 | 0.2979 | 0.3636 | 0.7745 |

**Final model selected: Logistic Regression.** Despite lower accuracy than Random Forest, it was
selected because it identifies far more genuinely at-risk employees (66% Recall on
`Attrition = Yes` vs. 30% for Random Forest) — which better serves the project's business goal of
flagging employees for proactive retention outreach, where missing a true at-risk employee is
more costly than an extra false alarm.

Full confusion matrices, classification reports, and ROC curves are in the notebook and in
`outputs/metrics/`.

## 10. Top 3 Drivers of Attrition

Derived directly from the trained Random Forest's feature importances (not assumed in advance):

1. **Monthly Income**
2. **Age**
3. **Total Working Years (Experience)**

`OverTime`, `YearsAtCompany`, and `YearsWithCurrManager` follow closely behind. These reflect
**predictive importance**, not proven causation — see Limitations below.

## 11. HR Insights (Summary)

- Overtime is associated with meaningfully higher attrition → review workload/staffing.
- Lower income and lower job level are associated with higher attrition → review compensation
  competitiveness, especially at entry levels.
- Younger, less-tenured employees leave more often → invest in onboarding and early-career
  development.
- Lower job satisfaction and work-life balance correlate with higher attrition → track via pulse
  surveys and manager training.
- **Sales** has the highest attrition rate (20.6%) and highest average predicted risk (44.8%);
  **Research & Development** is the most stable department (13.8% attrition).

Full department-level table is in `outputs/metrics/department_risk.csv` and in the executive
report.

## 12. Project Structure

```
employee-attrition-prediction/
│
├── data/
│   └── employee_data.csv
│
├── notebooks/
│   ├── employee_attrition_analysis.ipynb   # Full analysis, executed with real outputs
│   └── build_notebook.py                   # Script that (re)generates the .ipynb
│
├── models/
│   ├── attrition_model.joblib              # Final trained pipeline (preprocessing + model)
│   ├── model_metadata.joblib
│   └── model_metadata.json
│
├── src/
│   ├── preprocessing.py                    # Cleaning, encoding, ColumnTransformer, split
│   ├── train.py                            # Standalone script: trains + evaluates + saves
│   ├── predict.py                          # Reusable prediction function
│   └── utils.py                            # Risk categorization, small helpers
│
├── reports/
│   ├── build_report.py                     # Generates the executive PDF from real results
│   └── executive_hr_report.pdf
│
├── outputs/
│   ├── figures/                            # All EDA / evaluation charts (PNG)
│   ├── predictions/
│   │   └── at_risk_watchlist.csv           # Medium/High risk employees, no direct identifiers
│   └── metrics/                            # model_comparison.csv, feature importances,
│                                            # confusion matrices, classification reports,
│                                            # department_risk.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 13. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 14. How to Run

**Run the full notebook** (recommended — this is the main deliverable and reproduces every
result and chart described above):
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace employee_attrition_analysis.ipynb
# or open it interactively:
jupyter notebook employee_attrition_analysis.ipynb
```

**Or run the equivalent standalone training script**, which trains both models, evaluates them,
saves the final pipeline, and writes all metrics/watchlist/department-risk CSVs:
```bash
cd src
python train.py --data ../data/employee_data.csv --outdir ..
```

**Regenerate the executive PDF report** (after training has produced `models/` and
`outputs/`):
```bash
python reports/build_report.py
# or open it by:
start executive_hr_report.pdf # to view the pdf report
```

## 15. How to Make Predictions

```python
import sys
sys.path.append('src')
from predict import predict_attrition

employee = {
    "Age": 29, "DailyRate": 700, "DistanceFromHome": 15, "Education": 3,
    "EnvironmentSatisfaction": 2, "HourlyRate": 55, "JobInvolvement": 2, "JobLevel": 1,
    "JobSatisfaction": 2, "MonthlyIncome": 2800, "MonthlyRate": 12000, "NumCompaniesWorked": 3,
    "PercentSalaryHike": 12, "PerformanceRating": 3, "RelationshipSatisfaction": 2,
    "StockOptionLevel": 0, "TotalWorkingYears": 5, "TrainingTimesLastYear": 1,
    "WorkLifeBalance": 2, "YearsAtCompany": 2, "YearsInCurrentRole": 2,
    "YearsSinceLastPromotion": 0, "YearsWithCurrManager": 1,
    "BusinessTravel": "Travel_Frequently", "Department": "Sales", "EducationField": "Marketing",
    "Gender": "Male", "JobRole": "Sales Representative", "MaritalStatus": "Single", "OverTime": "Yes",
}

result = predict_attrition(employee)
print(result)
# {'Predicted Attrition': 'Yes', 'Attrition Probability': '99.6%', 'Risk Level': 'High'}
```

Or from the command line: `python src/predict.py` (runs on a built-in sample employee).

## 16. Limitations

- The model identifies **statistical patterns and associations**, not proof of causation.
- Historical HR data may reflect biases already present in past hiring, promotion, or management
  decisions.
- Employee behavior and organizational conditions can change over time; the model reflects a
  single historical snapshot.
- Predictions depend on the quality and representativeness of the dataset used to train it.
- Risk predictions should **support** HR decision-making, not automatically determine employment
  actions.
- Model performance is expected to change if applied to a different organization or workforce
  without retraining on that organization's own data.

## 17. Future Improvements

- Hyperparameter optimization (e.g. `GridSearchCV` / `RandomizedSearchCV`)
- k-fold cross-validation for more robust performance estimates
- Explainable AI with SHAP for per-employee explanation of risk drivers
- Probability calibration (e.g. `CalibratedClassifierCV`)
- Additional/more advanced classifiers (e.g. gradient boosting)
- Incorporating time-based / longitudinal employee data
- Real-time HR dashboard for the at-risk watch list
- Integration with HR Information Systems (HRIS)
- Periodic model monitoring and retraining as workforce data evolves