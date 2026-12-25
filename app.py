
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------
st.markdown("""
<style>
    .main {
        background-color: #101827;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background-color: #172235;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #1d3557, #263f60);
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #d9e5f5;
        font-size: 16px;
    }

    .result-card {
        padding: 25px;
        border-radius: 14px;
        margin: 15px 0;
        background-color: #183c32;
        border: 1px solid #28634e;
    }

    .result-card.warning {
        background-color: #482b2b;
        border: 1px solid #874747;
    }

    .result-card h2 {
        color: white;
        margin: 0;
    }

    .result-card p {
        color: #e2e8f0;
        margin-top: 8px;
    }

    div[data-testid="stMetric"] {
        background-color: #1b293b;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #34445b;
    }

    .small-note {
        color: #9caec2;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSOR
# --------------------------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load("employee_attrition_model.pkl")
    return bundle["model"], bundle["preprocessor"]


model, preprocessor = load_model()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>📊 Employee Attrition Prediction</h1>
    <p>
        Understand employee attrition risk using a
        Machine Learning-based Random Forest model.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Enter employee details in the sidebar and click "
    "'Predict Attrition' to view the result."
)


# --------------------------------------------------
# SIDEBAR INPUT FORM
# --------------------------------------------------
with st.sidebar:
    st.title("👤 Employee Details")
    st.caption("Enter the employee information below.")

    with st.form("employee_form"):

        with st.expander("Personal Information", expanded=True):
            Age = st.number_input("Age", 18, 60, 30)

            Gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            MaritalStatus = st.selectbox(
                "Marital Status",
                ["Single", "Married", "Divorced"]
            )

            DistanceFromHome = st.number_input(
                "Distance From Home", 1, 30, 5
            )

        with st.expander("Job Information", expanded=True):
            Department = st.selectbox(
                "Department",
                [
                    "Research & Development",
                    "Sales",
                    "Human Resources"
                ]
            )

            EducationField = st.selectbox(
                "Education Field",
                [
                    "Life Sciences", "Medical", "Marketing",
                    "Technical Degree", "Other",
                    "Human Resources"
                ]
            )

            BusinessTravel = st.selectbox(
                "Business Travel",
                [
                    "Travel_Rarely",
                    "Travel_Frequently",
                    "Non-Travel"
                ]
            )

            JobRole = st.selectbox(
                "Job Role",
                [
                    "Sales Executive",
                    "Research Scientist",
                    "Laboratory Technician",
                    "Manufacturing Director",
                    "Healthcare Representative",
                    "Manager",
                    "Sales Representative",
                    "Research Director",
                    "Human Resources"
                ],
                index=1
            )

            JobLevel = st.selectbox(
                "Job Level", [1, 2, 3, 4, 5], index=1
            )

            Education = st.selectbox(
                "Education", [1, 2, 3, 4, 5], index=2
            )

        with st.expander("Salary and Work Details", expanded=True):
            DailyRate = st.number_input(
                "Daily Rate", 0, 2000, 800
            )

            HourlyRate = st.number_input(
                "Hourly Rate", 0, 100, 70
            )

            MonthlyIncome = st.number_input(
                "Monthly Income", 1000, 200000, 5000
            )

            MonthlyRate = st.number_input(
                "Monthly Rate", 0, 30000, 15000
            )

            PercentSalaryHike = st.number_input(
                "Percent Salary Hike", 0, 100, 15
            )

            OverTime = st.selectbox(
                "Overtime", ["No", "Yes"]
            )

        with st.expander("Satisfaction and Performance", expanded=True):
            EnvironmentSatisfaction = st.selectbox(
                "Environment Satisfaction", [1, 2, 3, 4], index=2
            )

            JobInvolvement = st.selectbox(
                "Job Involvement", [1, 2, 3, 4], index=2
            )

            JobSatisfaction = st.selectbox(
                "Job Satisfaction", [1, 2, 3, 4], index=2
            )

            RelationshipSatisfaction = st.selectbox(
                "Relationship Satisfaction", [1, 2, 3, 4], index=2
            )

            WorkLifeBalance = st.selectbox(
                "Work-Life Balance", [1, 2, 3, 4], index=2
            )

            PerformanceRating = st.selectbox(
                "Performance Rating", [1, 2, 3, 4], index=2
            )

            StockOptionLevel = st.selectbox(
                "Stock Option Level", [0, 1, 2, 3], index=0
            )

        with st.expander("Work Experience", expanded=True):
            NumCompaniesWorked = st.number_input(
                "Number of Companies Worked", 0, 20, 2
            )

            TotalWorkingYears = st.number_input(
                "Total Working Years", 0, 50, 8
            )

            TrainingTimesLastYear = st.number_input(
                "Training Times Last Year", 0, 10, 3
            )

            YearsAtCompany = st.number_input(
                "Years at Company", 0, 50, 5
            )

            YearsInCurrentRole = st.number_input(
                "Years in Current Role", 0, 30, 3
            )

            YearsSinceLastPromotion = st.number_input(
                "Years Since Last Promotion", 0, 30, 1
            )

            YearsWithCurrManager = st.number_input(
                "Years with Current Manager", 0, 30, 3
            )

        submitted = st.form_submit_button(
            "🔍 Predict Attrition",
            use_container_width=True
        )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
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

    # Apply the original training preprocessor
    processed_data = preprocessor.transform(employee_data)

    # Use the original Random Forest model
    prediction = model.predict(processed_data)[0]
    probabilities = model.predict_proba(processed_data)[0]

    probability_by_class = {
        str(label): float(probability) * 100
        for label, probability in zip(model.classes_, probabilities)
    }

    yes_probability = probability_by_class["Yes"]
    no_probability = probability_by_class["No"]


    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------
    st.subheader("Prediction Dashboard")

    if prediction == "Yes":
        st.markdown("""
        <div class="result-card warning">
            <h2>⚠️ Employee May Leave</h2>
            <p>The model predicts possible employee attrition.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card">
            <h2>✅ Employee Likely to Stay</h2>
            <p>The model predicts that the employee is likely to stay.</p>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Attrition Probability",
            f"{yes_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Stay Probability",
            f"{no_probability:.2f}%"
        )

    st.divider()

    st.subheader("Prediction Probability Comparison")

    probability_data = pd.DataFrame({
        "Outcome": ["Stay (No)", "Leave (Yes)"],
        "Probability (%)": [no_probability, yes_probability]
    })

    st.bar_chart(
        probability_data.set_index("Outcome"),
        y="Probability (%)"
    )

    st.caption(
        "Probabilities are estimates generated by the trained "
        "Random Forest model. They do not guarantee an employee's "
        "future decision."
    )

else:
    st.info(
        "👈 Enter employee details in the sidebar and click "
        "**Predict Attrition** to see the prediction dashboard."
    )

    st.subheader("About This Application")
    st.write(
        "This application uses a Random Forest classification model "
        "to estimate employee attrition based on 30 employee features."
    )

    st.write(
        "**Model:** Random Forest Classifier  \n"
        "**Dataset:** IBM HR Employee Attrition Dataset  \n"
        "**Interface:** Streamlit"
    )
