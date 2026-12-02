import platform, importlib, json
from pathlib import Path

import joblib
import pandas as pd
from src.features import add_features

print("Python:", platform.python_version())
for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "fastapi",
          "pydantic", "joblib", "streamlit", "pytest"]:
    try:
        print(f"{m:<10}", importlib.import_module(m).__version__)
    except Exception as e:
        print(f"{m:<10} MISSING ({type(e).__name__})")

print(json.loads(Path("models/threshold.json").read_text(encoding="utf-8")))
pipe = joblib.load("models/best_model.joblib")
x = pd.DataFrame([{"type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0,
                   "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}])
print("probability:", pipe.predict_proba(add_features(x))[0, 1])