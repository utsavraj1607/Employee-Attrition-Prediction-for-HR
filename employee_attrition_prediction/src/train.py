import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from preprocessing import (
    load_raw_data,
    clean_data,
    encode_target,
    get_feature_lists,
    build_preprocessor,
    split_data,
    RANDOM_STATE,
)

RISK_THRESHOLDS = {"low": 0.30, "medium": 0.60}  # >=0.60 -> High risk


def categorize_risk(prob):
    if prob >= RISK_THRESHOLDS["medium"]:
        return "High"
    elif prob >= RISK_THRESHOLDS["low"]:
        return "Medium"
    else:
        return "Low"


def evaluate_model(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No", "Yes"])
    return metrics, cm, report, y_pred, y_proba


def main(data_path, output_dir):
    models_dir = os.path.join(output_dir, "models")
    metrics_dir = os.path.join(output_dir, "outputs", "metrics")
    predictions_dir = os.path.join(output_dir, "outputs", "predictions")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    # 1. Load & clean --------------------------------------------------
    df_raw = load_raw_data(data_path)
    df = clean_data(df_raw)
    df = encode_target(df)

    numeric_features, nominal_features = get_feature_lists(df)

    X = df[numeric_features + nominal_features]
    y = df["Attrition"]

    # 2. Split -----------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Logistic Regression pipeline ------------------------------------
    log_reg_preprocessor = build_preprocessor(
        numeric_features, nominal_features, scale_numeric=True
    )
    log_reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", log_reg_preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    log_reg_pipeline.fit(X_train, y_train)

    # 4. Random Forest pipeline -------------------------------------------
    rf_preprocessor = build_preprocessor(
        numeric_features, nominal_features, scale_numeric=False
    )
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", rf_preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)

    # 5. Evaluate ------------------------------------------------------
    results = []
    lr_metrics, lr_cm, lr_report, lr_pred, lr_proba = evaluate_model(
        "Logistic Regression", log_reg_pipeline, X_test, y_test
    )
    rf_metrics, rf_cm, rf_report, rf_pred, rf_proba = evaluate_model(
        "Random Forest", rf_pipeline, X_test, y_test
    )
    results.extend([lr_metrics, rf_metrics])

    comparison_df = pd.DataFrame(results).set_index("Model").round(4)
    comparison_df.to_csv(os.path.join(metrics_dir, "model_comparison.csv"))

    with open(os.path.join(metrics_dir, "logistic_regression_report.txt"), "w") as f:
        f.write(lr_report)
    with open(os.path.join(metrics_dir, "random_forest_report.txt"), "w") as f:
        f.write(rf_report)

    np.savetxt(os.path.join(metrics_dir, "lr_confusion_matrix.csv"), lr_cm, delimiter=",", fmt="%d")
    np.savetxt(os.path.join(metrics_dir, "rf_confusion_matrix.csv"), rf_cm, delimiter=",", fmt="%d")

    # 6. Select final model ------------------------------------------------
    # Business objective: prioritize Recall on Attrition=Yes (minimize
    # missed at-risk employees) while keeping reasonable precision/ROC-AUC.
    if rf_metrics["Recall"] >= lr_metrics["Recall"]:
        final_name, final_pipeline, final_metrics = "Random Forest", rf_pipeline, rf_metrics
    else:
        final_name, final_pipeline, final_metrics = "Logistic Regression", log_reg_pipeline, lr_metrics

    # 7. Feature importance --------------------------------------------
    # Random Forest importances (post-encoding feature names)
    rf_feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    rf_importances = rf_pipeline.named_steps["classifier"].feature_importances_
    rf_importance_df = (
        pd.DataFrame({"feature": rf_feature_names, "importance": rf_importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    rf_importance_df.to_csv(os.path.join(metrics_dir, "rf_feature_importance.csv"), index=False)

    # Logistic Regression coefficients
    lr_feature_names = log_reg_pipeline.named_steps["preprocessor"].get_feature_names_out()
    lr_coefs = log_reg_pipeline.named_steps["classifier"].coef_[0]
    lr_coef_df = (
        pd.DataFrame({"feature": lr_feature_names, "coefficient": lr_coefs})
        .assign(abs_coefficient=lambda d: d["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )
    lr_coef_df.to_csv(os.path.join(metrics_dir, "lr_coefficients.csv"), index=False)

    top3 = rf_importance_df.head(3)["feature"].tolist()

    # 8. Risk profiling on full dataset (using final model) ----------------
    full_proba = final_pipeline.predict_proba(X)[:, 1]
    risk_df = df.copy()
    risk_df["Attrition_Probability"] = full_proba
    risk_df["Risk_Category"] = risk_df["Attrition_Probability"].apply(categorize_risk)

    watchlist_cols = [
        "Department",
        "JobRole",
        "MonthlyIncome",
        "JobSatisfaction",
        "YearsAtCompany",
        "Attrition_Probability",
        "Risk_Category",
    ]
    watchlist = (
        risk_df[risk_df["Risk_Category"].isin(["High", "Medium"])][watchlist_cols]
        .sort_values("Attrition_Probability", ascending=False)
        .reset_index(drop=True)
    )
    watchlist.to_csv(os.path.join(predictions_dir, "at_risk_watchlist.csv"), index=False)

    # 9. Department-level risk analysis -------------------------------
    dept_risk = (
        risk_df.groupby("Department")
        .agg(
            Employees=("Attrition", "count"),
            Attrition_Rate=("Attrition", "mean"),
            Average_Risk=("Attrition_Probability", "mean"),
        )
        .round(4)
        .sort_values("Attrition_Rate", ascending=False)
    )
    dept_risk.to_csv(os.path.join(metrics_dir, "department_risk.csv"))

    # 10. Save model + metadata ----------------------------------------
    joblib.dump(final_pipeline, os.path.join(models_dir, "attrition_model.joblib"))

    metadata = {
        "final_model_name": final_name,
        "numeric_features": numeric_features,
        "nominal_features": nominal_features,
        "risk_thresholds": RISK_THRESHOLDS,
        "top3_drivers": top3,
        "test_set_size": len(X_test),
        "train_set_size": len(X_train),
        "final_model_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in final_metrics.items()},
    }
    joblib.dump(metadata, os.path.join(models_dir, "model_metadata.joblib"))
    with open(os.path.join(models_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete.")
    print("Final model selected:", final_name)
    print(comparison_df)
    print("Top 3 drivers (Random Forest importance):", top3)

    return {
        "comparison_df": comparison_df,
        "final_name": final_name,
        "final_pipeline": final_pipeline,
        "rf_importance_df": rf_importance_df,
        "lr_coef_df": lr_coef_df,
        "top3": top3,
        "dept_risk": dept_risk,
        "watchlist": watchlist,
        "X_test": X_test,
        "y_test": y_test,
        "lr_cm": lr_cm,
        "rf_cm": rf_cm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/employee_data.csv")
    parser.add_argument("--outdir", default="..")
    args = parser.parse_args()
    main(args.data, args.outdir)
