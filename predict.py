from joblib import load
import pandas as pd

model = load("model.joblib")
sample = pd.DataFrame([{
    "team1": "Chennai Super Kings",
    "team2": "Mumbai Indians",
    "toss_winner": "Chennai Super Kings",
    "toss_decision": "bat",
    "venue": "Chennai",
    "team1_strength": 8,
    "team2_strength": 8
}])
prob = model.predict_proba(sample)[0]
label = model.predict(sample)[0]
print("Illustrative prediction only.")
print("Predicted winner:", sample.iloc[0]["team1"] if label == 1 else sample.iloc[0]["team2"])
print("Model class probabilities:", prob)
