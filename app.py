
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved model and preprocessing object
@st.cache_resource
def load_model():
    bundle = joblib.load("employee_attrition_model.pkl")
    return bundle["model"], bundle["preprocessor"]

model, preprocessor = load_model()

# Application heading
st.title("Employee Attrition Prediction System")
st.write(
    "Enter employee details to estimate the possibility "
    "of employee attrition."
)

st.info(
    "This application uses the Random Forest model "
    "trained in the Google Colab project."
)

# Input form
with st.form("employee_form"):

    st.subheader("Employee Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        Age = st.number_input("Age", 18, 60, 30)
        BusinessTravel = st.selectbox(
            "Business Travel",
            ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
        )
        DailyRate = st.number_input("Daily Rate", 0, 2000, 800)
        Department = st.selectbox(
            "Department",
            ["Research & Development", "Sales", "Human Resources"]
        )
        DistanceFromHome = st.number_input(
            "Distance From Home", 1, 30, 5
        )
        Education = st.selectbox("Education", [1, 2, 3, 4, 5])
        EducationField = st.selectbox(
            "Education Field",
            [
                "Life Sciences", "Medical", "Marketing",
                "Technical Degree", "Other", "Human Resources"
            ]
        )
        EnvironmentSatisfaction = st.selectbox(
            "Environment Satisfaction", [1, 2, 3, 4]
        )

    with col2:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        HourlyRate = st.number_input("Hourly Rate", 0, 100, 70)
        JobInvolvement = st.selectbox(
            "Job Involvement", [1, 2, 3, 4]
        )
        JobLevel = st.selectbox("Job Level", [1, 2, 3, 4, 5])
        JobRole = st.selectbox(
            "Job Role",
            [
                "Sales Executive", "Research Scientist",
                "Laboratory Technician", "Manufacturing Director",
                "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director",
                "Human Resources"
            ]
        )
        JobSatisfaction = st.selectbox(
            "Job Satisfaction", [1, 2, 3, 4]
        )
        MaritalStatus = st.selectbox(
            "Marital Status", ["Single", "Married", "Divorced"]
        )
        MonthlyIncome = st.number_input(
            "Monthly Income", 1000, 200000, 5000
        )

    with col3:
        MonthlyRate = st.number_input(
            "Monthly Rate", 0, 30000, 15000
        )
        NumCompaniesWorked = st.number_input(
            "Number of Companies Worked", 0, 20, 2
        )
        OverTime = st.selectbox("Overtime", ["Yes", "No"])
        PercentSalaryHike = st.number_input(
            "Percent Salary Hike", 0, 100, 15
        )
        PerformanceRating = st.selectbox(
            "Performance Rating", [1, 2, 3, 4]
        )
        RelationshipSatisfaction = st.selectbox(
            "Relationship Satisfaction", [1, 2, 3, 4]
        )
        StockOptionLevel = st.selectbox(
            "Stock Option Level", [0, 1, 2, 3]
        )
        TotalWorkingYears = st.number_input(
            "Total Working Years", 0, 50, 8
        )

    st.subheader("Work Experience")

    col4, col5, col6 = st.columns(3)

    with col4:
        TrainingTimesLastYear = st.number_input(
            "Training Times Last Year", 0, 10, 3
        )
        WorkLifeBalance = st.selectbox(
            "Work Life Balance", [1, 2, 3, 4]
        )

    with col5:
        YearsAtCompany = st.number_input(
            "Years at Company", 0, 50, 5
        )
        YearsInCurrentRole = st.number_input(
            "Years in Current Role", 0, 30, 3
        )

    with col6:
        YearsSinceLastPromotion = st.number_input(
            "Years Since Last Promotion", 0, 30, 1
        )
        YearsWithCurrManager = st.number_input(
            "Years with Current Manager", 0, 30, 3
        )

    submitted = st.form_submit_button("Predict Attrition")

# Prediction
if submitted:

    employee_data = pd.DataFrame([{
        "Age": Age,
        "BusinessTravel": BusinessTravel,
        "DailyRate": DailyRate,
        "Department": Department,
        "DistanceFromHome": DistanceFromHome,
        "Education": Education,
        "EducationField": EducationField,
        "EnvironmentSatisfaction": EnvironmentSatisfaction,
        "Gender": Gender,
        "HourlyRate": HourlyRate,
        "JobInvolvement": JobInvolvement,
        "JobLevel": JobLevel,
        "JobRole": JobRole,
        "JobSatisfaction": JobSatisfaction,
        "MaritalStatus": MaritalStatus,
        "MonthlyIncome": MonthlyIncome,
        "MonthlyRate": MonthlyRate,
        "NumCompaniesWorked": NumCompaniesWorked,
        "OverTime": OverTime,
        "PercentSalaryHike": PercentSalaryHike,
        "PerformanceRating": PerformanceRating,
        "RelationshipSatisfaction": RelationshipSatisfaction,
        "StockOptionLevel": StockOptionLevel,
        "TotalWorkingYears": TotalWorkingYears,
        "TrainingTimesLastYear": TrainingTimesLastYear,
        "WorkLifeBalance": WorkLifeBalance,
        "YearsAtCompany": YearsAtCompany,
        "YearsInCurrentRole": YearsInCurrentRole,
        "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "YearsWithCurrManager": YearsWithCurrManager
    }])

    # Apply the same preprocessing used during training
    processed_data = preprocessor.transform(employee_data)

    # Predict attrition
    prediction = model.predict(processed_data)[0]

    probabilities = model.predict_proba(processed_data)[0]
    yes_index = list(model.classes_).index("Yes")
    attrition_probability = probabilities[yes_index] * 100

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error("Prediction: Employee may leave the organization.")
    else:
        st.success("Prediction: Employee is likely to stay.")

    st.metric(
        "Estimated Attrition Probability",
        f"{attrition_probability:.2f}%"
    )

    st.caption(
        "This is a model-generated estimate, not a guarantee "
        "of an employee's future decision."
    )
