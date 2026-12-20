# Deployment Guide

## 1. Run locally (VS Code)

```bash
# 1. open the EduPredict folder in VS Code, then open a terminal (Ctrl + `)
python --version                      # must be 3.11, 3.12 or 3.13

# 2. create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. install packages
pip install -r requirements.txt

# 4. start the app (trained models are already included)
streamlit run app.py
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Optional:
```bash
python -m src.train_models            # retrain all models (≈10 min on a laptop)
python setup_project.py               # download data if missing + train + create DB
pip install -r requirements-dev.txt
pytest                                # run the test suite
jupyter notebook notebooks/exploratory_data_analysis.ipynb
```

## 2. Put the project on GitHub

```bash
git init
git add .
git commit -m "EduPredict – initial version"
git branch -M main
git remote add origin https://github.com/<your-username>/EduPredict.git
git push -u origin main
```
`.gitignore` excludes the local database (`database/*.db`), virtual environments and extracted CSVs. The UCI zips in
`data/raw/` and the trained models in `models/` **are** committed, so the cloud app works immediately.

## 3. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → *Deploy a public app from GitHub*.
3. Repository: `<your-username>/EduPredict`, branch `main`, main file `app.py`.
4. **Advanced settings** → Python version **3.12**.
5. **Deploy**. The first start installs `requirements.txt` (a few minutes).

Notes:
- `.streamlit/config.toml` holds the theme and disables usage statistics.
- The app uses only relative paths (`config.py`), so it works the same in the cloud.
- The cloud file system is **temporary**: student records saved in SQLite are lost when the app restarts. That is
  acceptable for a demonstration; a real deployment would use a hosted database.
- There are no secrets or credentials in the project. Do not commit real student data.
