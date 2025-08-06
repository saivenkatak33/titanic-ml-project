import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("train.csv")

# Drop missing rows
df.dropna(subset=['Age', 'Fare', 'Embarked'], inplace=True)

# Encode categorical
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex'])
df['Embarked'] = le_embarked.fit_transform(df['Embarked'])

# New target: Pclass
X = df[['Sex', 'Age', 'Fare', 'SibSp', 'Parch']]
y = df['Pclass']

# Split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"✅ Validation Accuracy for Pclass prediction: {acc:.4f}")
