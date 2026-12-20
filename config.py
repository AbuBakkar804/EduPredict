"""
config.py - central configuration for EduPredict.

Every path, URL, default threshold and colour used anywhere in the project is
defined here, so there is exactly one place to change them.
All paths are built relative to this file, so the project works the same way
in VS Code, in a terminal, and on Streamlit Community Cloud.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Application identity
# ----------------------------------------------------------------------------
APP_NAME = "EduPredict"
APP_TAGLINE = "Student Intelligence & Academic Risk Analytics"
APP_FULL_NAME = f"{APP_NAME} – {APP_TAGLINE}"
PROJECT_TITLE = "Student Performance Analytics & Dropout Prediction System"
APP_VERSION = "1.0.0"

# ----------------------------------------------------------------------------
# Paths (relative to the project root)
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models"
DATABASE_DIR = ROOT_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "edupredict.db"
ASSETS_DIR = ROOT_DIR / "assets"
REPORTS_DIR = ROOT_DIR / "reports"
CSS_PATH = ASSETS_DIR / "custom.css"

for _d in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODELS_DIR, DATABASE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Datasets (official UCI Machine Learning Repository downloads)
# ----------------------------------------------------------------------------
DROPOUT_DATASET = {
    "name": "Predict Students' Dropout and Academic Success",
    "uci_id": 697,
    "page_url": "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success",
    "download_url": "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip",
    "zip_name": "predict_students_dropout_and_academic_success.zip",
    "csv_name": "data.csv",
    "citation": (
        "Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). "
        "Predict Students' Dropout and Academic Success [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89"
    ),
    "license": "CC BY 4.0",
}

PERFORMANCE_DATASET = {
    "name": "Student Performance",
    "uci_id": 320,
    "page_url": "https://archive.ics.uci.edu/dataset/320/student+performance",
    "download_url": "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
    "zip_name": "student_performance.zip",
    "csv_names": {"mat": "student-mat.csv", "por": "student-por.csv"},
    "citation": (
        "Cortez, P. (2008). Student Performance [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T"
    ),
    "license": "CC BY 4.0",
}

# Processed-file names
DROPOUT_PROCESSED_CSV = PROCESSED_DIR / "dropout_processed.csv"
PERFORMANCE_PROCESSED_CSV = PROCESSED_DIR / "performance_processed.csv"
DROPOUT_OOF_CSV = PROCESSED_DIR / "dropout_oof_predictions.csv"
DROPOUT_OOF_EARLY_CSV = PROCESSED_DIR / "dropout_oof_predictions_early.csv"

# ----------------------------------------------------------------------------
# Model artefacts
# ----------------------------------------------------------------------------
DROPOUT_MODEL_PATH = MODELS_DIR / "dropout_model.pkl"              # best model, all features
DROPOUT_EARLY_MODEL_PATH = MODELS_DIR / "dropout_early_model.pkl"  # best model, enrolment-time features
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"
PERFORMANCE_MODEL_PATH = MODELS_DIR / "performance_model.pkl"
PERFORMANCE_NO_PRIOR_MODEL_PATH = MODELS_DIR / "performance_model_no_prior.pkl"
DROPOUT_METRICS_PATH = MODELS_DIR / "dropout_metrics.json"
PERFORMANCE_METRICS_PATH = MODELS_DIR / "performance_metrics.json"
EXPLAIN_PATH = MODELS_DIR / "explainability.joblib"
MODEL_REGISTRY_PATH = MODELS_DIR / "model_registry.json"

# ----------------------------------------------------------------------------
# Machine-learning settings
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80 % train / 20 % test, stratified by target
CV_FOLDS = 5              # folds for hyper-parameter search and out-of-fold predictions
TARGET_CLASSES = ["Dropout", "Enrolled", "Graduate"]
POSITIVE_CLASS = "Dropout"  # the class we care most about detecting

# ----------------------------------------------------------------------------
# Risk thresholds on the estimated probability of "Dropout"
#   p < low_max                -> LOW
#   low_max <= p < medium_max  -> MEDIUM
#   p >= medium_max            -> HIGH
# These are defaults only; users can change them in the app (saved in SQLite).
# ----------------------------------------------------------------------------
DEFAULT_RISK_THRESHOLDS = {"low_max": 0.30, "medium_max": 0.60}

# ----------------------------------------------------------------------------
# Colours (dark navy / white / blue palette)
# Outcome colours use a colour-blind-checked categorical order.
# Risk colours are "status" colours and are always shown together with a text label.
# ----------------------------------------------------------------------------
NAVY = "#0B1F3A"
NAVY_2 = "#13294B"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
TEXT = "#191919"
TEXT_MUTED = "#5B6472"
GRID = "#E5E9F0"

STATUS_COLORS = {"Graduate": "#257de0", "Dropout": "#f47230", "Enrolled": "#00b894"}
RISK_COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#dc3c3d"}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#dc3c3d"], [0.5, "#efefef"], [1.0, "#1757ac"]]
