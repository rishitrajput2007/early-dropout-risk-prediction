
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "iti_student_dropout_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "iti_xgboost_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "iti_xgboost_metadata.joblib"

METRICS_PATH = BASE_DIR / "reports" / "iti_xgboost_metrics.json"
IMPORTANCE_PATH = BASE_DIR / "reports" / "iti_xgboost_feature_importance.csv"
REPORT_PATH = BASE_DIR / "reports" / "iti_xgboost_classification_report.txt"
CONFUSION_PATH = BASE_DIR / "reports" / "iti_xgboost_confusion_matrix.csv"


st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 2. LOAD TRAINED MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, metadata


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


@st.cache_data
def load_feature_importance():
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH)
    return pd.DataFrame()


@st.cache_data
def load_confusion_matrix():
    if CONFUSION_PATH.exists():
        return pd.read_csv(CONFUSION_PATH)
    return pd.DataFrame()


try:
    model, metadata = load_model()
    dataset = load_dataset()
    metrics = load_metrics()
    importance = load_feature_importance()
    confusion = load_confusion_matrix()

except Exception as error:
    st.error("Unable to load the project files.")
    st.exception(error)
    st.stop()


# ============================================================
# 3. FEATURE CONFIGURATION
# ============================================================

TARGET = metadata.get("target_column", "dropout")

FEATURES = metadata.get("features")

if not FEATURES:
    FEATURES = [column for column in dataset.columns if column != TARGET]

CATEGORICAL_FEATURES = metadata.get("categorical_features", [])
NUMERIC_FEATURES = metadata.get("numeric_features", [])

# Fallback if metadata does not contain feature types.
if not CATEGORICAL_FEATURES:
    CATEGORICAL_FEATURES = [
        column for column in FEATURES
        if column in dataset.select_dtypes(include=["object", "category"]).columns
    ]

if not NUMERIC_FEATURES:
    NUMERIC_FEATURES = [
        column for column in FEATURES
        if column not in CATEGORICAL_FEATURES
    ]

THRESHOLD = float(metadata.get("threshold", 0.5))

# Only use the trained model's threshold for the actual classification.
# These labels do not claim to be independently validated risk bands.


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_probability(input_df):
    """Return predicted dropout probabilities."""
    probabilities = model.predict_proba(input_df[FEATURES])[:, 1]
    return probabilities


def get_prediction(probability):
    """Apply the threshold selected during model validation."""
    if probability >= THRESHOLD:
        return "Dropout"
    return "No Dropout"


def get_flag(probability):
    """Explain the result without inventing extra risk thresholds."""
    if probability >= THRESHOLD:
        return "At or above model threshold"
    return "Below model threshold"


def generate_recommendations(student):
    """Generate practical support suggestions from student indicators."""

    recommendations = []

    if student.get("attendance_rate", 100) < 60:
        recommendations.append(
            "Attendance support: Discuss attendance barriers and create "
            "a weekly attendance improvement plan."
        )

    if student.get("test_scores_avg", 100) < 60:
        recommendations.append(
            "Academic support: Arrange subject-wise revision, practice "
            "tests, and regular formative assessments."
        )

    if student.get("backlogs", 0) >= 2:
        recommendations.append(
            "Backlog support: Prepare a recovery timetable and provide "
            "additional mentoring for pending subjects."
        )

    if student.get("practical_skills_rating", 100) < 60:
        recommendations.append(
            "Practical training: Provide extra laboratory sessions "
            "and supervised hands-on practice."
        )

    if student.get("motivation_score", 10) <= 4:
        recommendations.append(
            "Motivation support: Conduct mentoring sessions and "
            "set achievable academic goals."
        )

    if student.get("stress_levels") == "High":
        recommendations.append(
            "Well-being support: Offer access to student counselling "
            "and regular check-ins."
        )

    if student.get("family_support") == "Low":
        recommendations.append(
            "Personal support: Arrange a supportive mentor and "
            "appropriate communication with the student."
        )

    if student.get("financial_aid_status") == "No":
        recommendations.append(
            "Financial support: Check eligibility for scholarships, "
            "fee assistance, or other available support."
        )

    if student.get("internet_connectivity_issues") == "Frequent Issues":
        recommendations.append(
            "Digital access: Provide access to institute computers, "
            "offline learning materials, or connectivity support."
        )

    if student.get("part_time_work") == "Yes":
        recommendations.append(
            "Time management: Discuss work-study balance and "
            "whether timetable flexibility is possible."
        )

    if student.get("career_alignment") == "Low":
        recommendations.append(
            "Career guidance: Arrange career counselling to connect "
            "the student's course with their career interests."
        )

    if student.get("ragging_experience") == "Yes":
        recommendations.append(
            "Student safety: Follow the institute's confidential "
            "anti-ragging and student protection procedures."
        )

    if student.get("location_type") == "Rural":
        recommendations.append(
            "Access support: Check whether travel distance or "
            "transport availability is affecting attendance."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular academic monitoring, mentoring, "
            "and periodic progress reviews."
        )

    return recommendations


def show_prediction_result(student, probability):
    prediction = get_prediction(probability)

    st.subheader("Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dropout Probability", f"{probability * 100:.2f}%")

    with col2:
        st.metric("Model Prediction", prediction)

    with col3:
        st.metric("Validation Threshold", f"{THRESHOLD * 100:.2f}%")

    st.progress(float(max(0, min(1, probability))))

    if prediction == "Dropout":
        st.warning(
            "The predicted probability is at or above the model threshold. "
            "Consider reviewing the student's support needs."
        )
    else:
        st.success(
            "The predicted probability is below the model threshold. "
            "Continue routine academic monitoring."
        )

    st.caption(
        f"Classification status: {get_flag(probability)}. "
        "This is a model output, not a confirmed student outcome."
    )

    st.subheader("Student Support Recommendations")

    recommendations = generate_recommendations(student)

    for recommendation in recommendations:
        st.write("• " + recommendation)


def find_metric(possible_names):
    """Find a metric in the saved JSON, including nested dictionaries."""

    def search_dictionary(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.lower() in possible_names and isinstance(value, (int, float)):
                    return float(value)

            for value in obj.values():
                result = search_dictionary(value)
                if result is not None:
                    return result

        return None

    return search_dictionary(metrics)


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🎓 Student Dropout System")

st.sidebar.write("AI/ML Based Early Warning Prototype")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Individual Prediction",
        "Bulk Prediction",
        "Model Insights",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Model:** XGBoost")
st.sidebar.write(f"**Features:** {len(FEATURES)}")
st.sidebar.write(f"**Threshold:** {THRESHOLD:.4f}")

st.sidebar.caption(
    "Research prototype trained using a synthetic student dataset."
)


# ============================================================
# 6. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🎓 Early Dropout & At-Risk Student Prediction")
    st.write(
        "An AI/ML prototype that analyses student academic, "
        "socio-economic, engagement, and personal indicators "
        "to estimate dropout probability."
    )

    total_students = len(dataset)
    dropout_count = (dataset[TARGET] == "Yes").sum()
    non_dropout_count = (dataset[TARGET] == "No").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_students:,}")
    col2.metric("Dropout Records", f"{dropout_count:,}")
    col3.metric("Non-Dropout Records", f"{non_dropout_count:,}")
    col4.metric("Input Features", len(FEATURES))

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Dataset Target Distribution")

        target_counts = dataset[TARGET].value_counts()
        st.bar_chart(target_counts)

    with right:
        st.subheader("Dataset Overview")

        st.write("Dataset: ITI Student Dropout Synthetic Dataset")
        st.write(f"Total records: {total_students:,}")
        st.write(f"Input features: {len(FEATURES)}")
        st.write(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
        st.write(f"Numerical features: {len(NUMERIC_FEATURES)}")
        st.write("Missing values:", int(dataset.isnull().sum().sum()))
        st.write("Duplicate records:", int(dataset.duplicated().sum()))

    st.divider()

    st.subheader("How the System Works")

    st.write("""
    1. Student information is entered manually or uploaded through CSV.
    2. The trained preprocessing pipeline handles missing values and
       categorical encoding.
    3. The XGBoost model estimates the probability of dropout.
    4. The validation-selected threshold determines the predicted class.
    5. The system displays possible student support recommendations.
    """)


# ============================================================
# 7. INDIVIDUAL STUDENT PREDICTION
# ============================================================

elif page == "Individual Prediction":

    st.title("👤 Individual Student Prediction")

    st.write(
        "Enter the student's information below to estimate "
        "their dropout probability."
    )

    with st.form("individual_prediction_form"):

        student_input = {}

        st.subheader("Student Information")

        for feature in FEATURES:

            if feature in CATEGORICAL_FEATURES:

                options = sorted(
                    dataset[feature].dropna().astype(str).unique().tolist()
                )

                if not options:
                    options = ["Unknown"]

                student_input[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options
                )

            elif feature in NUMERIC_FEATURES:

                values = pd.to_numeric(
                    dataset[feature], errors="coerce"
                ).dropna()

                if values.empty:
                    minimum = 0.0
                    maximum = 100.0
                    default = 0.0
                else:
                    minimum = float(values.min())
                    maximum = float(values.max())
                    default = float(values.median())

                if minimum == maximum:
                    maximum = minimum + 1.0

                if feature in [
                    "age", "backlogs", "num_siblings"
                ]:
                    student_input[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=int(round(default)),
                        step=1
                    )
                else:
                    student_input[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=minimum,
                        max_value=maximum,
                        value=max(minimum, min(default, maximum)),
                        step=0.5
                    )

            else:
                st.warning(f"Feature type not recognised: {feature}")

        submitted = st.form_submit_button(
            "Predict Student Outcome",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame([student_input])
        input_df = input_df[FEATURES]

        try:
            probability = float(get_probability(input_df)[0])

            st.divider()

            show_prediction_result(
                student_input,
                probability
            )

        except Exception as error:
            st.error("Prediction could not be completed.")
            st.exception(error)


# ============================================================
# 8. BULK STUDENT PREDICTION
# ============================================================

elif page == "Bulk Prediction":

    st.title("📁 Bulk Student Prediction")

    st.write(
        "Upload a CSV file containing multiple students. "
        "The system will predict dropout probability for every row."
    )

    sample_data = dataset[FEATURES].head(10)

    st.download_button(
        "Download Sample CSV Template",
        data=sample_data.to_csv(index=False).encode("utf-8"),
        file_name="iti_sample_bulk_input.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload student CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            bulk_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(bulk_data.head(10), use_container_width=True)

            missing_columns = [
                feature for feature in FEATURES
                if feature not in bulk_data.columns
            ]

            if missing_columns:

                st.error(
                    "Your CSV is missing these required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(bulk_data) == 0:

                st.warning("The uploaded CSV contains no student records.")

            else:

                if st.button(
                    "Generate Bulk Predictions",
                    type="primary"
                ):

                    input_data = bulk_data[FEATURES].copy()

                    probabilities = get_probability(input_data)

                    results = bulk_data.copy()

                    results["dropout_probability"] = (
                        probabilities * 100
                    ).round(2)

                    results["predicted_outcome"] = [
                        get_prediction(float(p))
                        for p in probabilities
                    ]

                    results["model_threshold"] = THRESHOLD

                    results["threshold_status"] = [
                        get_flag(float(p))
                        for p in probabilities
                    ]

                    st.success(
                        f"Successfully generated predictions "
                        f"for {len(results)} students."
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.subheader("Prediction Summary")

                    summary = results["predicted_outcome"].value_counts()

                    st.bar_chart(summary)

                    st.download_button(
                        "Download Prediction Results",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="student_dropout_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error("Unable to process the uploaded CSV.")
            st.exception(error)


# ============================================================
# 9. MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    st.title("📊 Model Insights and Performance")

    st.write(
        "The following results are from the held-out test set "
        "saved during model training."
    )

    test_metrics = metrics.get("test_metrics", {})

    metric_items = [
        ("Accuracy", test_metrics.get("accuracy")),
        ("Dropout Precision", test_metrics.get("precision_dropout")),
        ("Dropout Recall", test_metrics.get("recall_dropout")),
        ("Dropout F1 Score", test_metrics.get("f1_dropout")),
        ("ROC-AUC", test_metrics.get("roc_auc")),
        ("PR-AUC", test_metrics.get("pr_auc_average_precision"))
    ]

    metric_columns = st.columns(3)

    for index, (name, value) in enumerate(metric_items):
        with metric_columns[index % 3]:
            if value is not None:
                st.metric(name, f"{value * 100:.2f}%")
            else:
                st.metric(name, "Unavailable")

    st.divider()

    st.subheader("Dataset and Training Information")

    split = metrics.get("split", {})

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Records", split.get("train_rows", 0))
    col2.metric("Validation Records", split.get("validation_rows", 0))
    col3.metric("Testing Records", split.get("test_rows", 0))

    st.write("**Threshold selection:**", metrics.get("threshold_selection", "Not available"))
    st.write("**Selected threshold:**", f"{metrics.get('selected_threshold', THRESHOLD):.4f}")


    
    st.caption(
        f"Classification threshold selected on validation data: "
        f"{THRESHOLD:.4f}"
    )

    st.divider()

    st.subheader("Top Feature Importance")

    if not importance.empty:

        importance_columns = importance.columns.tolist()

        if "feature" in importance_columns and "importance" in importance_columns:

            top_features = (
                importance.sort_values(
                    "importance", ascending=False
                ).head(15).sort_values("importance")
            )

            chart_data = top_features.set_index("feature")[
                ["importance"]
            ]

            st.bar_chart(chart_data)

            with st.expander("View complete feature importance table"):
                st.dataframe(
                    importance.sort_values(
                        "importance", ascending=False
                    ),
                    use_container_width=True
                )

        else:
            st.warning("Unexpected feature importance file format.")

    else:
        st.info("Feature importance report is not available.")

    st.divider()


    st.subheader("Confusion Matrix")

    matrix_values = metrics.get("confusion_matrix", [])
    matrix_labels = metrics.get(
        "confusion_matrix_labels",
        ["No Dropout", "Dropout"]
    )

    if matrix_values:
        matrix_df = pd.DataFrame(
            matrix_values,
            index=["Actual " + label for label in matrix_labels],
            columns=["Predicted " + label for label in matrix_labels]
        )

        st.dataframe(matrix_df, use_container_width=True)

        st.caption(
            "Rows represent actual outcomes; columns represent model predictions."
        )
    else:
        st.info("Confusion matrix data is unavailable.")

    
    if REPORT_PATH.exists():
        with st.expander("View Classification Report"):
            report_text = REPORT_PATH.read_text(encoding="utf-8")
            st.code(report_text, language="text")

    with st.expander("Important Model Limitation"):
        st.write("""
        This model was trained and evaluated on a synthetic dataset.

        Its test performance reflects patterns in that generated dataset.
        The results should not be interpreted as evidence of equivalent
        performance on real students.

        Feature importance indicates how the model uses input variables.
        It does not prove that a feature causes dropout.
        """)


# ============================================================
# 10. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader("Project Title")

    st.write("Early Dropout & At-Risk Student Prediction System")

    st.subheader("Objective")

    st.write("""
    The objective is to develop a machine learning prototype that
    analyses student academic, socio-economic, engagement, and
    personal indicators to estimate dropout probability and
    highlight possible areas where student support may be needed.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Programming Language: Python
    - Machine Learning: XGBoost
    - Data Processing: Pandas and NumPy
    - Machine Learning Pipeline: Scikit-learn
    - Model Storage: Joblib
    - Frontend: Streamlit
    - Visualisation: Streamlit charts
    """)

    st.subheader("Dataset Information")

    st.write("""
    - Dataset: ITI Student Dropout Synthetic Dataset
    - Records: 7,000
    - Input features: 22
    - Target: dropout (Yes/No)
    - Source data: Synthetic, generated programmatically
    """)

    st.subheader("Important Limitations")

    st.warning("""
    This is an academic research prototype, not a validated
    real-world student assessment system.

    The dataset contains synthetic records rather than actual
    student records. Its generated relationships may contribute
    to the high model performance.

    The test_scores_avg field is an assessment/test-score indicator;
    the dataset documentation does not establish that it specifically
    represents formative quiz scores.

    Predictions should never be used alone to make decisions about
    a student's education, admission, or academic status.
    """)

    st.subheader("Conclusion")

    st.write("""
    The project demonstrates how a gradient-boosted decision tree
    model can process multiple student indicators, estimate
    dropout probability, and suggest possible support interventions.
    Further validation using appropriately collected real-world
    data would be necessary before practical deployment.
    """)


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.caption(
    "Early Dropout & At-Risk Student Prediction System | "
    "Academic AI/ML Prototype | XGBoost"
)
