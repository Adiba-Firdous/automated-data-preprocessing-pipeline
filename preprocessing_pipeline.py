"""
Task 3: Automated preprocessing pipeline for the Titanic dataset.

Downloads the public Titanic dataset, preprocesses numeric and categorical
features, evaluates a simple classifier, and saves the fitted preprocessing
pipeline + model with joblib.
"""
from pathlib import Path
import urllib.request

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "titanic.csv"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

# Download dataset if it is not already present.
if not DATA_PATH.exists():
    print("Downloading Titanic dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)

df = pd.read_csv(DATA_PATH)

# Select a clear set of numeric and categorical input columns.
numeric_features = ["age", "fare", "sibsp", "parch"]
categorical_features = ["sex", "embarked", "class", "who", "alone"]
target = "survived"

required = numeric_features + categorical_features + [target]
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

X = df[numeric_features + categorical_features].copy()
y = df[target].copy()

# Numeric preprocessing: fill missing values, then standardize.
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical preprocessing: fill missing values, then one-hot encode.
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

# Combine both transformations in one ColumnTransformer.
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features),
])

# Complete ML pipeline: preprocessing + classifier.
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Fitting preprocessing + classification pipeline...")
model_pipeline.fit(X_train, y_train)

predictions = model_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

model_path = MODEL_DIR / "titanic_preprocessing_pipeline.joblib"
joblib.dump(model_pipeline, model_path)

report = classification_report(y_test, predictions)
report_path = OUTPUT_DIR / "evaluation_report.txt"
report_path.write_text(
    f"Dataset rows: {len(df)}\n"
    f"Training rows: {len(X_train)}\n"
    f"Testing rows: {len(X_test)}\n"
    f"Test accuracy: {accuracy:.4f}\n\n"
    f"Classification report:\n{report}",
    encoding="utf-8",
)

print(f"\nTest accuracy: {accuracy:.4f}")
print(f"Saved fitted pipeline: {model_path}")
print(f"Saved evaluation report: {report_path}")

# Demonstrate that the saved pipeline can be loaded and reused.
loaded_pipeline = joblib.load(model_path)
sample_prediction = loaded_pipeline.predict(X_test.head(3))
print("Predictions for first 3 test rows:", sample_prediction.tolist())
