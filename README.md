# IPL Match Outcome Prediction (AI/ML Internship Demo)
A small supervised-learning project demonstrating preprocessing, model training, evaluation and prediction using Python and scikit-learn.

## Important data note
The included CSV is a small illustrative/demo dataset, not official IPL historical data. Model scores from it are not meaningful for real match forecasting. Replace it with a properly licensed, cleaned historical dataset before drawing conclusions.

## Setup
```bash
python -m venv venv
# Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
```
The script trains a Random Forest classifier, prints a holdout accuracy and saves `model.joblib`.
Then run:
```bash
python predict.py
```
