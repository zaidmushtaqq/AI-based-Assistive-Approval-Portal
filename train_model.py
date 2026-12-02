import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Sample historical approval records
data = {
    'amount': [5000, 120000, 15000, 300000, 8000, 95000, 2000, 250000, 12000, 180000],
    'urgency': [2, 5, 3, 5, 1, 4, 2, 4, 2, 5],
    'past_rejections': [0, 2, 0, 3, 0, 1, 0, 2, 0, 1],
    'auto_recommended': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# 2. Separate features (X) and target label (y)
X = df[['amount', 'urgency', 'past_rejections']]
y = df['auto_recommended']

# 3. Train the 50-tree Random Forest Classifier
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)

# 4. Save the trained model to disk
with open('approval_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Success! Model saved as approval_model.pkl")