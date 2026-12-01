from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent / "data.csv"

df = pd.read_csv(DATA_PATH)
X = df[["feature1", "feature2"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")
