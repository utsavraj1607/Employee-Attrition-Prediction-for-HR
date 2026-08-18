import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

RANDOM_STATE = 42

# Columns that carry no predictive information (IDs, constants) and are
# safe to drop. Verified against the actual dataset before dropping.
COLUMNS_TO_DROP = ["EmployeeNumber", "EmployeeCount", "StandardHours", "Over18"]

# Nominal categorical features (no natural order) -> One-Hot Encoding
NOMINAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

# Numerical / already-ordinal-encoded features (Education, JobSatisfaction,
# EnvironmentSatisfaction, etc. are already stored as ordered integers
# 1-4/1-5 in this dataset, so no additional ordinal encoding step is
# needed for them - they are treated as numeric/ordinal as-is).
NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw HR CSV file from disk."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic, safe cleaning:
      - Drop duplicate rows
      - Drop identifier / constant columns that carry no signal
      - Leave legitimate numeric outliers untouched (they may represent
        real employees, e.g. very long-tenured staff)
    """
    df = df.copy()
    df = df.drop_duplicates()

    existing_drop_cols = [c for c in COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=existing_drop_cols)

    return df


def encode_target(df: pd.DataFrame, target_col: str = "Attrition") -> pd.DataFrame:
    """Map Yes/No target to 1/0 while keeping an interpretable label column."""
    df = df.copy()
    df["Attrition_Label"] = df[target_col]
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})
    return df


def get_feature_lists(df: pd.DataFrame):
    """Return (numeric_features, nominal_features) actually present in df."""
    numeric = [c for c in NUMERIC_FEATURES if c in df.columns]
    nominal = [c for c in NOMINAL_FEATURES if c in df.columns]
    return numeric, nominal


def build_preprocessor(numeric_features, nominal_features, scale_numeric=True):
    """
    Build a ColumnTransformer that:
      - Scales numeric features (only needed/used for Logistic Regression)
      - One-Hot Encodes nominal categorical features
    Fitting happens exclusively inside a Pipeline on the training split,
    so no information from the test set leaks into preprocessing.
    """
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    categorical_transformer = OneHotEncoder(handle_unknown="ignore", drop="first")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, nominal_features),
        ]
    )
    return preprocessor


def split_data(X, y, test_size=0.2, random_state=RANDOM_STATE):
    """Stratified train/test split (attrition is imbalanced ~16% positive)."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
