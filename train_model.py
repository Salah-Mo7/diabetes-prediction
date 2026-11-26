import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def load_data():
    """Load the Pima Indians Diabetes dataset from a public URL."""
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ]
    df = pd.read_csv(url, names=columns)
    return df

def clean_data(df):
    """Replace impossible zero values with the median of each column."""
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols] = df[cols].replace(0, df[cols].median())
    return df

def main():
    # 1. Load data
    df = load_data()
    print("Dataset loaded successfully.")
    print(f"Total instances: {len(df)}")

    # 2. Clean data
    df = clean_data(df)
    print("Data cleaned: zero values replaced with median.")

    # 3. Split features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # 4. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 6. Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # 7. Predict and evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 8. Save the model and scaler
    joblib.dump(model, 'diabetes_model.pkl')
    joblib.dump(scaler, 'diabetes_scaler.pkl')
    print("\nModel and Scaler saved successfully.")

if __name__ == "__main__":
    main()