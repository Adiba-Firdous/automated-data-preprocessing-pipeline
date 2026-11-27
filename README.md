# Task 3 – Automated Data Preprocessing Pipeline

## Project objective
Build a reusable Scikit-learn preprocessing pipeline that automatically:
- separates numeric and categorical columns;
- fills missing numeric and categorical values;
- scales numeric features with `StandardScaler`;
- encodes categorical features with `OneHotEncoder`;
- combines transformations with `ColumnTransformer`;
- fits the complete pipeline on Titanic training data; and
- saves the fitted pipeline with `joblib`.

## Project structure

```text
task3_preprocessing_pipeline/
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── preprocessing_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset, trained model, and evaluation report are generated when the script runs.
They are not committed as empty or misleading placeholder files.

## Setup

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```cmd
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python preprocessing_pipeline.py
```

The script downloads the public Titanic dataset into `data/titanic.csv` if it is
not already present, trains and evaluates the pipeline, then creates:

- `models/titanic_preprocessing_pipeline.joblib`
- `outputs/evaluation_report.txt`

An internet connection is needed only for the first dataset download.

## How the pipeline works

```text
Titanic dataset
      |
      v
Select input columns
      |
      v
ColumnTransformer
   /          \
  v            v
Numeric       Categorical
  |              |
Median imputer   Most-frequent imputer
  |              |
StandardScaler   OneHotEncoder
   \             /
    \           /
     v         v
   Logistic Regression
          |
          v
       Evaluation
          |
          v
   Save with joblib
```

### Numeric columns
`age`, `fare`, `sibsp`, `parch`

### Categorical columns
`sex`, `embarked`, `class`, `who`, `alone`

### Target
`survived`

## Reuse the saved pipeline

After running the training script, load the saved pipeline:

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/titanic_preprocessing_pipeline.joblib")

new_data = pd.DataFrame([{
    "age": 25,
    "fare": 32.0,
    "sibsp": 0,
    "parch": 0,
    "sex": "female",
    "embarked": "S",
    "class": "Third",
    "who": "woman",
    "alone": True,
}])

prediction = pipeline.predict(new_data)
print("Predicted survival class:", int(prediction[0]))
```

Use the same input column names and compatible data types when making predictions.

## Notes
- The pipeline learns imputation, scaling, and encoding parameters from the
  training split only, helping avoid data leakage.
- `handle_unknown="ignore"` allows the encoder to handle categories not seen
  during training.
- This is an educational classification project, not a production or
  decision-making system.
