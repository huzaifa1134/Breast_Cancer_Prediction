import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer

# Dataset load karein
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target

# Training aur testing data alag karein
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model train karein
model = LogisticRegression(max_iter=10000, random_state=42)
model.fit(X_train, y_train)

# Model ko save karein
joblib.dump(model, 'cancer_model.joblib')
print("Model kamyabi se save ho gaya hai. Ab aap Streamlit app chala sakte hain.")