import os
import joblib
import pandas as pd

from utils import format_prediction_output

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "attrition_model.joblib")


def load_model(model_path: str = MODEL_PATH):
    return joblib.load(model_path)


def predict_attrition(employee: dict, model=None, model_path: str = MODEL_PATH) -> dict:
    """
    Predict attrition probability for a single employee.

    Parameters
    ----------
    employee : dict
        Raw employee feature values, e.g.
        {
            "Age": 34, "DailyRate": 800, "DistanceFromHome": 5, "Education": 3,
            "EnvironmentSatisfaction": 3, "HourlyRate": 60, "JobInvolvement": 3,
            "JobLevel": 2, "JobSatisfaction": 2, "MonthlyIncome": 4500,
            "MonthlyRate": 15000, "NumCompaniesWorked": 2, "PercentSalaryHike": 13,
            "PerformanceRating": 3, "RelationshipSatisfaction": 3,
            "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 2,
            "WorkLifeBalance": 2, "YearsAtCompany": 4, "YearsInCurrentRole": 3,
            "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 3,
            "BusinessTravel": "Travel_Rarely", "Department": "Sales",
            "EducationField": "Marketing", "Gender": "Male",
            "JobRole": "Sales Executive", "MaritalStatus": "Single", "OverTime": "Yes",
        }
    model : trained sklearn Pipeline, optional (loaded from disk if not provided)

    Returns
    -------
    dict with keys: 'Predicted Attrition', 'Attrition Probability', 'Risk Level'
    """
    if model is None:
        model = load_model(model_path)

    X_new = pd.DataFrame([employee])
    probability = model.predict_proba(X_new)[0, 1]
    return format_prediction_output(probability)


if __name__ == "__main__":
    sample_employee = {
        "Age": 29,
        "DailyRate": 700,
        "DistanceFromHome": 15,
        "Education": 3,
        "EnvironmentSatisfaction": 2,
        "HourlyRate": 55,
        "JobInvolvement": 2,
        "JobLevel": 1,
        "JobSatisfaction": 2,
        "MonthlyIncome": 2800,
        "MonthlyRate": 12000,
        "NumCompaniesWorked": 3,
        "PercentSalaryHike": 12,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 2,
        "StockOptionLevel": 0,
        "TotalWorkingYears": 5,
        "TrainingTimesLastYear": 1,
        "WorkLifeBalance": 2,
        "YearsAtCompany": 2,
        "YearsInCurrentRole": 2,
        "YearsSinceLastPromotion": 0,
        "YearsWithCurrManager": 1,
        "BusinessTravel": "Travel_Frequently",
        "Department": "Sales",
        "EducationField": "Marketing",
        "Gender": "Male",
        "JobRole": "Sales Representative",
        "MaritalStatus": "Single",
        "OverTime": "Yes",
    }
    result = predict_attrition(sample_employee)
    for k, v in result.items():
        print(f"{k}: {v}")
