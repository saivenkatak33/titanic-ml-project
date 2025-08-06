import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load training data
train = pd.read_csv("train.csv")

# Drop rows with missing Age/Embarked
train.dropna(subset=['Age', 'Embarked'], inplace=True)

# Separate encoders
sex_encoder = LabelEncoder()
embarked_encoder = LabelEncoder()

# Fit and transform on train
train['Sex'] = sex_encoder.fit_transform(train['Sex'])
train['Embarked'] = embarked_encoder.fit_transform(train['Embarked'])

# Select features and target
features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
X = train[features]
y = train['Survived']

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy check
val_preds = model.predict(X_val)
acc = accuracy_score(y_val, val_preds)
print(f"✅ Validation Accuracy: {acc:.4f}")

# ---------- Predict on test.csv ----------
test = pd.read_csv("test.csv")

# Fix missing values (safe way)
test['Age'] = test['Age'].fillna(train['Age'].median())
test['Fare'] = test['Fare'].fillna(train['Fare'].median())
test['Embarked'] = test['Embarked'].fillna('S')

# Encode test using SAME encoders
test['Sex'] = sex_encoder.transform(test['Sex'])
test['Embarked'] = embarked_encoder.transform(test['Embarked'])

# Predict
X_test = test[features]
test_preds = model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Survived': test_preds
})
submission.to_csv("submission.csv", index=False)
print("📄 submission.csv created — ready to submit to Kaggle!")
