# Fraud Detection - live demo

Streamlit app that scores mobile-money transactions with a saved XGBoost pipeline
(`models/best_model.joblib`, threshold in `models/threshold.json`).
It runs standalone: no API is needed, the app loads the model directly.

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a new GitHub repository (see commands below).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. **Create app** -> pick the repository and the `main` branch.
4. **Main file path:** `app/streamlit_app.py`
5. **Advanced settings -> Python version:** choose 3.11 or 3.12 (the pinned packages need >= 3.11).
6. **Deploy**.

```bash
git init
git add .
git commit -m "Fraud detection demo"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Updating the model
Replace `models/best_model.joblib` and `models/threshold.json` and push again.
Keep the versions in `requirements.txt` identical to the ones used for training.
## Tech Stack
- Python
- XGBoost
- Streamlit
