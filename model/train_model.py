import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



diabetes_data=pd.read_csv('datasets\diabetes_clean_data.csv')
data = pd.DataFrame(diabetes_data)
print(data.head())

X, Y = data.drop('Outcome', axis=1), data['Outcome']

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)


scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Convert back to DataFrame for better readability (optional)
x_train_scaled = pd.DataFrame(x_train_scaled, columns=x_train.columns, index=x_train.index)
x_test_scaled = pd.DataFrame(x_test_scaled, columns=x_test.columns, index=x_test.index)

print("Scaled Training Data:")
print(x_train_scaled.head())

print("\nScaled Test Data:")
print(x_test_scaled.head())

# Train a Random Forest Classifier(I find RandomForestClassifier is best for this problem according to my EDA on Diabetes_Detections.ipynb)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train_scaled, y_train)


#save the model to a joblib file
joblib.dump(model, 'model/diabetes_model.joblib')

print("Model trained and saved successfully.")
