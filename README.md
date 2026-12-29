# 🎓 Early Dropout & At-Risk Student Prediction System

An XGBoost-powered machine learning application for identifying students who may be at risk of dropping out.

<p align="center">

**Machine Learning | XGBoost | Python | Streamlit**

</p>

---

## 📌 Project Overview

Student dropout is a significant challenge for educational institutions. Identifying students who may be at risk at an early stage can help institutions understand potential problems and provide appropriate academic and personal support.

The **Early Dropout & At-Risk Student Prediction System** is a machine learning-based web application that estimates student dropout risk using academic performance, socioeconomic conditions, engagement and personal indicators.

The system uses an **XGBoost classification model** to estimate dropout probability and presents the results through an interactive Streamlit dashboard.

**Project Objective:** Develop an early-warning machine learning prototype that analyses student-related indicators and supports data-driven student intervention.

> ⚠️ **Research Disclaimer:** This project uses a synthetically generated dataset. Its evaluation results do not establish real-world predictive performance.

---

## 🚀 Application Features

| Feature | Description |
|---|---|
| 📊 Dashboard | Overview of dataset statistics and student outcomes. |
| 👨‍🎓 Individual Prediction | Enter student details and estimate dropout probability. |
| 📁 Bulk Prediction | Upload CSV files to predict multiple student records. |
| 📈 Model Insights | Explore model performance, feature importance and evaluation results. |
| 💡 Support Recommendations | Display rule-based suggestions based on student risk indicators. |
| 📥 CSV Export | Download bulk prediction results. |
| 🔎 Result Filtering | Filter bulk prediction results using available criteria. |
| ✅ CSV Validation | Check missing columns, invalid numeric values and unexpected categories. |
| 📝 Assessment Report | Download an individual assessment report. |
| 🕘 Session History | Review and export assessments from the current session. |
| ⚙️ Settings and Help | Manage themes, session data and access common questions. |
| 🌓 Light and Dark Themes | Switch between light and dark dashboard appearances. |

---

## 📸 Application Screenshots

The following screenshots demonstrate the application's main features and user interface.

## 📸 Application Screenshots

### 1. Dashboard

An overview of dataset statistics, student outcomes and important project information.

![Dashboard](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/dashboard-1.png)

### 2. Individual Student Prediction

Enter student information to estimate dropout probability and view the assessment.

![Individual Prediction](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/individual-prediction-1.png)

Additional view of the individual assessment and recommendations.

![Individual Prediction Results](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/individual-prediction-2.png)

### 3. Bulk Student Prediction

Upload a CSV file containing multiple student records and generate predictions.

![Bulk Prediction Upload](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/bulk-prediction-1.png)

View prediction results and export the processed records.

![Bulk Prediction Results](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/bulk-prediction-2.png)

### 4. Model Insights

Explore model evaluation metrics, feature importance and the confusion matrix.

![Model Insights](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/model-insights-1.png)

### 5. Project Information

Learn about the project objectives, dataset, methodology and limitations.

![About Project](https://raw.githubusercontent.com/rishitrajput2007/early-dropout-risk-prediction/main/screenshots/about-project-1.png)

---

## 🧠 Machine Learning Approach

This project uses **Extreme Gradient Boosting (XGBoost)**, an ensemble learning algorithm based on gradient-boosted decision trees.

### Model Development Workflow

```text
Dataset Collection
       |
       ▼
Data Understanding & Exploration
       |
       ▼
Data Preprocessing
       |
       ▼
Feature Encoding & Transformation
       |
       ▼
Train / Validation / Test Split
       |
       ▼
XGBoost Model Training
       |
       ▼
Model Configuration
       |
       ▼
Validation-Based Threshold Selection
       |
       ▼
Model Evaluation
       |
       ▼
Model Serialization
       |
       ▼
Streamlit Web Application
       |
       ▼
Student Dropout Risk Prediction
```

### Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | XGBoost Classifier |
| Number of estimators | 600 |
| Maximum tree depth | 5 |
| Learning rate | 0.04 |
| Minimum child weight | 3 |
| Subsample | 0.85 |
| Column sampling | 0.85 |
| Objective | Binary Logistic |
| Evaluation metric | Log Loss |
| Selected threshold | 0.3521 |

The classification threshold was selected using the maximum F1-score on the validation dataset.

---

## 📊 Model Performance

The model was evaluated using a separate held-out test dataset.

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 94.29% |
| Dropout Precision | 90.29% |
| Dropout Recall | 97.11% |
| Dropout F1-Score | 93.58% |
| ROC-AUC | 99.20% |
| PR-AUC | 98.96% |

### Confusion Matrix

| Actual / Predicted | No Dropout | Dropout |
|---|---:|---:|
| No Dropout | 553 | 47 |
| Dropout | 13 | 437 |

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 4,900 |
| Validation | 1,050 |
| Testing | 1,050 |
| **Total** | **7,000** |

> **Important:** These results measure performance within the generated synthetic dataset. They should not be treated as evidence that the model will achieve similar results on real students.

---

## 📂 Dataset Information

**Dataset:** ITI Student Dropout Synthetic Dataset – Kaggle

**Dataset Creator:** prince2004patel

**License:** CC0 1.0 Universal – Public Domain

### Dataset Summary

| Property | Value |
|---|---|
| Total records | 7,000 |
| Input features | 22 |
| Categorical features | 11 |
| Numerical features | 11 |
| Target variable | `dropout` |
| Target classes | Yes / No |
| Missing values | 0 |
| Duplicate records | 0 |

### Feature Categories

**1. Demographic Information**
- Age
- Gender
- Location type
- Family income
- Distance to institute

**2. Academic Information**
- 10th-grade marks
- Program enrolled
- Attendance rate
- Average test scores
- Practical skills rating
- Backlogs

**3. Engagement and Support**
- Financial aid status
- Part-time work
- Teaching quality rating

**4. Personal and Social Indicators**
- Career alignment
- Motivation score
- Family support
- Stress levels
- Number of siblings
- Parents' education
- Ragging experience
- Internet connectivity issues

The dataset is synthetically generated and does not contain real student records.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| XGBoost | Machine learning classification |
| Scikit-learn | Preprocessing, evaluation and ML pipeline |
| Pandas | Dataset manipulation |
| NumPy | Numerical operations |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control and project hosting |

---

## 🏗️ Project Structure

```text
early-dropout-risk-prediction/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── iti_student_dropout_dataset.csv
│
├── models/
│   ├── iti_xgboost_pipeline.joblib
│   └── iti_xgboost_metadata.joblib
│
├── reports/
│   ├── iti_xgboost_metrics.json
│   ├── iti_xgboost_feature_importance.csv
│   ├── iti_xgboost_classification_report.txt
│   └── iti_xgboost_confusion_matrix.csv
│
├── screenshots/
│   ├── dashboard-1.png
│   ├── individual-prediction-1.png
│   ├── individual-prediction-2.png
│   ├── bulk-prediction-1.png
│   ├── bulk-prediction-2.png
│   ├── model-insights-1.png
│   └── about-project-1.png
│
├── src/
│   ├── iti_xgboost_app.py
│   └── train_iti_xgboost.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 💻 Installation and Execution

Follow these steps to run the project locally.

### 1. Clone the Repository

```powershell
git clone https://github.com/rishitrajput2007/early-dropout-risk-prediction.git
```

### 2. Navigate to the Project Directory

```powershell
cd early-dropout-risk-prediction
```

### 3. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 4. Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```powershell
streamlit run src/iti_xgboost_app.py
```

The application will open in your browser at the local Streamlit address.

---

## 🌐 Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:** [Open Early Dropout & At-Risk Student Prediction System](https://early-dropout-risk-prediction-4pxpacjsupneh6an5qe6ho.streamlit.app/)

**GitHub Repository:** [early-dropout-risk-prediction](https://github.com/rishitrajput2007/early-dropout-risk-prediction)

---

## ⚠️ Limitations and Responsible Use

- The model is trained using synthetic data rather than real institutional student records.
- Synthetic relationships may make model evaluation scores higher than performance on real-world data.
- Predictions represent estimated risk, not certainty.
- The model should not be used as the sole basis for academic or administrative decisions.
- Real-world validation, fairness assessment and institutional approval are necessary before practical use.
- `test_scores_avg` represents average test scores in the dataset; it is not specifically documented as formative quiz scores.

---

## 🔮 Future Enhancements

- Validate the model using appropriately authorised real-world student data.
- Introduce SHAP-based model explainability.
- Improve fairness evaluation across different student groups.
- Add model monitoring and periodic retraining.
- Integrate with institutional student information systems.
- Develop more detailed student-support recommendation mechanisms.

---

## 👨‍💻 Author

**Developed as an individual academic AI/ML project.**

**GitHub:** [@rishitrajput2007](https://github.com/rishitrajput2007)

---

⭐ If you find this project interesting, consider giving the repository a star!

<p align="center">

**Built with Python, XGBoost and Streamlit.**

</p>