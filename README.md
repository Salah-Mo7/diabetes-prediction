# Diabetes Prediction Project

A Machine Learning project that predicts whether a patient has diabetes based on diagnostic measurements.

## Dataset

- **Source:** Pima Indians Diabetes Dataset
- **Total Instances:** 768
- **Features:** 8 (Glucose, Blood Pressure, BMI, Age, etc.)
- **Target:** Binary classification (1 = Diabetic, 0 = Non-Diabetic)

## Project Structure

| File | Description |
|------|-------------|
| train_model.py | Main script (data loading, training, evaluation) |
| requirements.txt | Required libraries |
| README.md | Project documentation |
| diabetes_model.pkl | Saved model (generated after running) |
| diabetes_scaler.pkl | Saved scaler (generated after running) |

## Data Cleaning

Impossible zero values in columns like Glucose, BloodPressure, BMI, etc., were replaced with the median of each column to handle hidden missing data.

## Models Evaluated

| Model | Accuracy |
|-------|----------|
| Logistic Regression | 76.62% |
| Random Forest | 72.08% |

The best-performing model is **Logistic Regression**.

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run the main script:
   python train_model.py

## Author

- **Cheikh Moussa Salah**

## License

This project is open-source and available for educational purposes.