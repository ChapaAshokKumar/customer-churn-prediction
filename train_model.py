import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression   
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report)


# Load the data
df = pd.read_csv('dataset/customer_churn.csv')

# Separate features and target
X = df.drop(columns=['customer_id','churn'])
y = df['churn']

# columns to be defined
categorical_features = ['contract_type', 'internet_service','payment_method']
numerical_features = ['age', 'tenure', 'monthly_charges', 'support_calls']

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('categorical',OneHotEncoder(handle_unknown='ignore'),categorical_features)
    ],
    remainder='passthrough'
)

# creating ML pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LogisticRegression(max_iter=1000, random_state=42))
])


# now split dataset
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Training model
model.fit(x_train,y_train)

# Prediction
y_pred = model.predict(x_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy of the model is: {accuracy*100:.2f}%")
cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix:\n{cm}")
report = classification_report(y_test, y_pred)
print(f"Classification Report:\n{report}")

# save the model
os.makedirs('model',exist_ok=True)
joblib.dump(model,"model/customer_churn.pkl")

print("Model Saved Successfully!")