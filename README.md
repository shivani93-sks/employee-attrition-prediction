# Employee Attrition Prediction System

## Project Overview
The Employee Attrition Prediction System is a machine learning application that predicts whether an employee is likely to leave an organization based on employee-related information.

The project uses the Random Forest algorithm and provides an interactive interface developed using Streamlit.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Imbalanced-learn (SMOTENC)
- Joblib
- Streamlit
- Google Colab

## Dataset
The project uses the IBM HR Employee Attrition dataset, containing 1,470 employee records and 35 original columns.

## Data Preprocessing
- Explored and analyzed the dataset.
- Checked missing values and duplicate records.
- Removed unnecessary and constant columns.
- Separated numerical and categorical features.
- Applied feature scaling and one-hot encoding.
- Used SMOTENC to handle class imbalance in the training data.

## Machine Learning Model
Random Forest Classifier was selected as the final model after comparing multiple machine learning algorithms.

**Model Performance:**
- Accuracy: 86.05%
- Precision: 57.89%
- Recall: 46.81%
- F1-Score: 51.76%
- ROC-AUC: 81.72%

## Application Features
- Interactive employee information form.
- Employee attrition prediction.
- Displays predicted attrition status.
- Displays attrition probability.

## Live Application
[Open Employee Attrition Prediction System](https://shivani93-sks-employee-attrition-prediction-app-84w2mg.streamlit.app/)

## How to Run Locally

1. Clone the repository:
   `git clone https://github.com/shivani93-sks/employee-attrition-prediction.git`

2. Open the project folder.

3. Install dependencies:
   `pip install -r requirements.txt`

4. Run the application:
   `streamlit run app.py`

## Repository Structure

- `app.py` – Streamlit application.
- `employee_attrition_model.pkl` – Saved Random Forest model and preprocessing pipeline.
- `requirements.txt` – Required Python libraries.

## Conclusion
This project demonstrates how machine learning can be used to analyze employee data and predict potential employee attrition.
