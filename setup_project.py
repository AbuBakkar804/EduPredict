"""
setup_project.py - one command to prepare everything.

    python setup_project.py          # get datasets (download if missing) + train all models
    python setup_project.py --fast   # quicker training for a first test

Steps: 1) make sure both UCI datasets are in data/raw (downloads them from the UCI
repository if they are missing), 2) train and save every model, 3) create the database.
"""
import argparse

from src import data_loader, database
from src import train_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    print("Step 1/3 – datasets")
    print("  dropout dataset:", data_loader.ensure_dropout_dataset())
    print("  performance dataset:", list(data_loader.ensure_performance_dataset().values()))
    print("Step 2/3 – training models (this can take several minutes)")
    train_models.main(fast=args.fast)
    print("Step 3/3 – database")
    database.init_db()
    print("All done. Start the app with:  streamlit run app.py")
