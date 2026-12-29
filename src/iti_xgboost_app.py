from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Success | Early Warning Dashboard", page_icon="🎓", layout="wide")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "iti_student_dropout_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "iti_xgboost_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "iti_xgboost_metadata.joblib"
METRICS_PATH = BASE_DIR / "reports" / "iti_xgboost_metrics.json"
IMPORTANCE_PATH = BASE_DIR / "reports" / "iti_xgboost_feature_importance.csv"
REPORT_PATH = BASE_DIR / "reports" / "iti_xgboost_classification_report.txt"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--purple:#6558e8;--purple2:#8175ff;--ink:#202039;--muted:#85849c;--line:#e9e8f2;--surface:#fff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f5f5fb;color:var(--ink)}
.block-container{max-width:1500px;padding:1.45rem 2rem 2.4rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#6257df 0%,#5549ce 100%);min-width:250px}
[data-testid="stSidebar"] *{color:#fff}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#f0efff}
[data-testid="stSidebar"] hr{border-color:#ffffff35}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.55rem .7rem;border-radius:10px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff20}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#dedcff!important}
h1,h2,h3{font-family:Manrope,sans-serif!important;letter-spacing:-.035em;color:#25243e}
h1{font-size:2rem!important}
[data-testid="stMetric"]{background:#fff;border:1px solid #eeedf5;border-radius:17px;padding:17px 19px;box-shadow:0 8px 24px #27204a0a;min-height:120px}
[data-testid="stMetricLabel"]{color:#85849c!important;font-weight:600}
[data-testid="stMetricValue"]{color:#292744!important;font-weight:800}
[data-testid="stMetricDelta"]{font-size:.76rem}
[data-testid="stForm"],[data-testid="stFileUploader"],[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid #ecebf4;border-radius:16px}
[data-testid="stForm"]{padding:1.15rem}
[data-testid="stFileUploader"]{padding:.7rem}
.hero{background:linear-gradient(115deg,#29254c 0%,#4b3e91 58%,#7665e9 100%);border-radius:22px;padding:2rem 2.2rem;color:#fff;margin:.1rem 0 1.35rem;box-shadow:0 14px 35px #4c3d9a24}
.kicker{color:#c9c3ff;text-transform:uppercase;font-size:.72rem;font-weight:800;letter-spacing:.16em;margin-bottom:.65rem}
.hero h1{color:#fff!important;font-size:clamp(2rem,3.6vw,2.8rem)!important;line-height:1.12;font-weight:800;max-width:760px;margin:0 0 .7rem}
.hero p{color:#e5e1ff;font-size:.96rem;line-height:1.65;max-width:760px;margin-bottom:.9rem}
.chip{display:inline-block;border:1px solid #ffffff40;background:#ffffff18;color:#fff;border-radius:99px;padding:.34rem .7rem;font-size:.73rem;font-weight:700;margin:.2rem .25rem 0 0}
.eyebrow{color:#7165db;text-transform:uppercase;letter-spacing:.13em;font-size:.7rem;font-weight:800;margin-bottom:.2rem}
.note{color:#85849c;font-size:.88rem;margin-top:-.25rem;margin-bottom:1rem}
.tile{background:#fff;border:1px solid #ecebf4;border-radius:16px;padding:1.05rem;min-height:135px;box-shadow:0 7px 20px #27204a08}
.tile-icon{font-size:1.45rem;margin-bottom:.45rem;color:#7064df}
.tile-title{font-size:.98rem;font-weight:800;color:#292744;margin-bottom:.3rem}
.tile-copy{font-size:.83rem;line-height:1.5;color:#85849c}
.info{background:#f0efff;border:1px solid #dfdcff;border-radius:12px;padding:.9rem 1rem;color:#51469f;font-size:.87rem;line-height:1.55}
.warn{background:#fff8e9;border:1px solid #f3e1b8;border-radius:12px;padding:.9rem 1rem;color:#76551a;font-size:.86rem;line-height:1.55}
.footer{text-align:center;color:#9998aa;font-size:.74rem;padding:1.2rem 0 .2rem}
div.stButton>button,div.stFormSubmitButton>button,[data-testid="stDownloadButton"]>button,.stLinkButton>a{border-radius:11px!important;font-weight:750!important;min-height:2.65rem!important}
div.stButton>button[kind="primary"],div.stFormSubmitButton>button[kind="primary"],[data-testid="stDownloadButton"]>button,.stLinkButton>a{background:#6558e8!important;border:1px solid #6558e8!important;color:#fff!important}
div.stButton>button:hover,div.stFormSubmitButton>button:hover,[data-testid="stDownloadButton"]>button:hover,.stLinkButton>a:hover{background:#5145cb!important;border-color:#5145cb!important;color:#fff!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:#6558e8!important}
#MainMenu,footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(METADATA_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}

@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH) if IMPORTANCE_PATH.exists() else pd.DataFrame()

try:
    model, metadata = load_model()
    data = load_data()
    metrics = load_metrics()
    importance = load_importance()
except Exception as exc:
    st.error("The application could not load its model or project data.")
    st.exception(exc)
    st.stop()

TARGET = metadata.get("target_column", "dropout")
FEATURES = metadata.get("features") or [c for c in data.columns if c != TARGET]
CAT = metadata.get("categorical_features", []) or list(data[FEATURES].select_dtypes(include=["object", "category"]).columns)
NUM = metadata.get("numeric_features", []) or [c for c in FEATURES if c not in CAT]
THRESHOLD = float(metadata.get("threshold", 0.5))
TOTAL = len(data)
DROPOUTS = int((data[TARGET].astype(str).str.lower() == "yes").sum())
NON_DROPOUTS = int((data[TARGET].astype(str).str.lower() == "no").sum())

def predict_proba(frame):
    return model.predict_proba(frame[FEATURES])[:, 1]

def predict_label(p):
    return "Dropout" if float(p) >= THRESHOLD else "No Dropout"

def support_actions(student):
    items = []
    rules = [
        ("attendance_rate", lambda v: v < 60, "Attendance support", "Discuss barriers and agree on a weekly attendance improvement plan."),
        ("test_scores_avg", lambda v: v < 60, "Academic support", "Arrange subject revision, practice tests and regular formative assessments."),
        ("backlogs", lambda v: v >= 2, "Backlog support", "Create a recovery timetable and provide additional mentoring."),
        ("practical_skills_rating", lambda v: v < 60, "Practical training", "Offer extra laboratory sessions and supervised hands-on practice."),
        ("motivation_score", lambda v: v <= 4, "Mentoring", "Set achievable academic goals and schedule regular check-ins."),
    ]
    for field, condition, title, message in rules:
        value = student.get(field)
        if value is not None and condition(value):
            items.append((title, message))
    categorical_rules = [
        ("stress_levels", "High", "Well-being support", "Offer access to student counselling and confidential check-ins."),
        ("family_support", "Low", "Personal support", "Offer a supportive mentor and discuss appropriate support options."),
        ("financial_aid_status", "No", "Financial support", "Check eligibility for scholarships, fee assistance or other support."),
        ("internet_connectivity_issues", "Frequent Issues", "Digital access", "Consider institute computer access, offline material or connectivity support."),
        ("part_time_work", "Yes", "Time management", "Discuss work-study balance and possible timetable flexibility."),
        ("career_alignment", "Low", "Career guidance", "Offer counselling to connect the programme with the student's interests."),
        ("ragging_experience", "Yes", "Student safety", "Follow confidential anti-ragging and student-protection procedures."),
        ("location_type", "Rural", "Access support", "Check whether travel distance or transport availability affects attendance."),
    ]
    for field, expected, title, message in categorical_rules:
        if student.get(field) == expected:
            items.append((title, message))
    return items or [("Continue monitoring", "Continue routine academic monitoring, mentoring and periodic progress reviews.")]

def page_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="note">{description}</div>', unsafe_allow_html=True)

def show_result(student, probability):
    label = predict_label(probability)
    a,b,c = st.columns(3)
    a.metric("Estimated dropout probability", f"{probability:.1%}")
    b.metric("Model classification", label)
    c.metric("Validation threshold", f"{THRESHOLD:.1%}")
    st.progress(float(max(0,min(1,probability))))
    if label == "Dropout":
        st.warning("The estimate is at or above the model threshold. Review the student's circumstances and consider supportive follow-up.")
    else:
        st.success("The estimate is below the model threshold. Continue routine academic monitoring.")
    st.caption("This is a model estimate, not a confirmed student outcome.")
    st.markdown("### Suggested support actions")
    for title, message in support_actions(student):
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(message)

def navigate(name):
    st.session_state["nav"] = name

with st.sidebar:
    st.markdown("""
    <div style="padding:.45rem 0 1rem">
      <div style="font-size:2rem">✦</div>
      <div style="font-family:Manrope,sans-serif;font-size:1.18rem;font-weight:800;color:white">STUDENT SUCCESS</div>
      <div style="font-size:.7rem;letter-spacing:.13em;color:#8de2d5;font-weight:700">EARLY WARNING ANALYTICS</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.caption("APPEARANCE")
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    st.toggle("Dark mode", key="dark_mode", help="Switch between light and dark appearance.")
    st.caption("WORKSPACE")
    if "nav" not in st.session_state:
        st.session_state["nav"] = "Overview"
    page = st.radio("Navigation", ["Overview","Individual Assessment","Bulk Assessment","Model Performance","Project Information"], key="nav", label_visibility="collapsed",
                    format_func=lambda x: {"Overview":"⌂   Overview","Individual Assessment":"◎   Individual Assessment","Bulk Assessment":"▤   Bulk Assessment","Model Performance":"▥   Model Performance","Project Information":"ⓘ   Project Information"}.get(x,x))
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.markdown('<span style="background:#164d4b;color:#9ce8dc;padding:5px 9px;border-radius:20px;font-size:.74rem;font-weight:700">● XGBoost pipeline loaded</span>', unsafe_allow_html=True)
    st.write("")
    st.caption(f"Input indicators · {len(FEATURES)}")
    st.caption(f"Decision threshold · {THRESHOLD:.4f}")
    st.markdown("---")
    st.caption("Academic research prototype")
    st.caption("Synthetic dataset · Not for consequential decisions")

# Apply the selected theme after the sidebar toggle has been rendered.
if st.session_state.get("dark_mode", False):
    st.markdown("""
    <style>
    .stApp{background:#11101d!important;color:#eeedfa!important}
    [data-testid="stHeader"]{background:#11101d!important}
    .block-container h1,.block-container h2,.block-container h3,.block-container p,
    .block-container li,.block-container label,.block-container [data-testid="stMarkdownContainer"]{color:#eeedfa}
    [data-testid="stMetric"],[data-testid="stForm"],[data-testid="stFileUploader"],
    [data-testid="stVerticalBlockBorderWrapper"]{background:#1d1b2d!important;border-color:#343149!important;color:#eeedfa!important}
    [data-testid="stMetricLabel"],[data-testid="stCaptionContainer"],.note,.tile-copy{color:#aaa7c0!important}
    [data-testid="stMetricValue"],.tile-title{color:#f6f4ff!important}
    .tile{background:#1d1b2d!important;border-color:#343149!important}
    input,textarea,[data-baseweb="select"]>div{background:#27243a!important;color:#f6f4ff!important;border-color:#49445f!important}
    [data-testid="stDataFrame"]{background:#1d1b2d!important}
    [data-testid="stDataFrame"] *{color:#eeedfa!important}
    .info{background:#292444!important;border-color:#494078!important;color:#d8d1ff!important}
    .warn{background:#392d1b!important;border-color:#6d542d!important;color:#ffe4ae!important}
    div.stButton>button,div.stFormSubmitButton>button,[data-testid="stDownloadButton"]>button,.stLinkButton>a{background:#7669f0!important;border-color:#7669f0!important;color:#fff!important}
    </style>
    """, unsafe_allow_html=True)

if page == "Overview":
    st.markdown(f"""
    <div class="hero">
      <div class="kicker">Student success · intelligence dashboard</div>
      <h1>Early support starts<br>with better insight.</h1>
      <p>Explore student indicators, estimate dropout probability and identify records that may benefit from timely academic or personal support.</p>
      <span class="chip">XGBoost prediction engine</span>
      <span class="chip">{len(FEATURES)} input indicators</span>
      <span class="chip">Individual + bulk assessment</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="eyebrow">OVERVIEW</div>', unsafe_allow_html=True)
    st.subheader("Student analytics")
    st.markdown('<div class="note">Dataset-level indicators from the synthetic training dataset. These are not live institutional counts.</div>', unsafe_allow_html=True)

    test_metrics = metrics.get("test_metrics", {})
    roc = test_metrics.get("roc_auc")
    dropout_pct = DROPOUTS / TOTAL if TOTAL else 0
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Student records", f"{TOTAL:,}", "Synthetic dataset")
    k2.metric("Dropout-labelled", f"{DROPOUTS:,}", f"{dropout_pct:.1%} of records")
    k3.metric("No-dropout labelled", f"{NON_DROPOUTS:,}", f"{1-dropout_pct:.1%} of records")
    k4.metric("Test ROC-AUC", f"{float(roc):.1%}" if roc is not None else "N/A", "Held-out test split")

    st.write("")
    left,right = st.columns([1.55,1])
    with left:
        st.markdown("### Dataset outcome distribution")
        outcome = data[TARGET].astype(str).value_counts().rename_axis("Outcome").reset_index(name="Students")
        st.bar_chart(outcome.set_index("Outcome"), y="Students", color="#7669e8")
        st.caption("Counts reflect the labels in the supplied synthetic dataset.")
    with right:
        st.markdown("### Model snapshot")
        m1,m2 = st.columns(2)
        precision = test_metrics.get("precision_dropout")
        recall = test_metrics.get("recall_dropout")
        m1.metric("Dropout precision", f"{float(precision):.1%}" if precision is not None else "N/A")
        m2.metric("Dropout recall", f"{float(recall):.1%}" if recall is not None else "N/A")
        st.markdown('<div class="info"><strong>Decision threshold</strong><br>' + f'{THRESHOLD:.1%}' + '<br><span style="font-size:.8rem">Selected using the validation split.</span></div>', unsafe_allow_html=True)
        st.write("")
        st.button("View model performance →", use_container_width=True, on_click=navigate, args=("Model Performance",))

    st.write("")
    st.markdown('<div class="eyebrow">QUICK ACCESS</div>', unsafe_allow_html=True)
    st.subheader("Your workspace")
    x,y,z = st.columns(3)
    with x:
        st.markdown('<div class="tile"><div class="tile-icon">◎</div><div class="tile-title">Individual assessment</div><div class="tile-copy">Enter one student profile and review the estimated probability with suggested support actions.</div></div>', unsafe_allow_html=True)
        st.button("Assess a student", type="primary", use_container_width=True, on_click=navigate, args=("Individual Assessment",))
    with y:
        st.markdown('<div class="tile"><div class="tile-icon">▤</div><div class="tile-title">Bulk assessment</div><div class="tile-copy">Upload a student CSV, process multiple records and export the prediction report.</div></div>', unsafe_allow_html=True)
        st.button("Upload student data", use_container_width=True, on_click=navigate, args=("Bulk Assessment",))
    with z:
        st.markdown('<div class="tile"><div class="tile-icon">▥</div><div class="tile-title">Model insights</div><div class="tile-copy">Inspect evaluation metrics, feature importance and the confusion matrix.</div></div>', unsafe_allow_html=True)
        st.button("Explore model", use_container_width=True, on_click=navigate, args=("Model Performance",))

    st.write("")
    st.markdown("### Indicator coverage")
    group_cols = st.columns(4)
    groups = [
        ("Academic","Attendance, average test scores, practical skills and backlogs"),
        ("Socioeconomic","Family income, financial aid and access factors"),
        ("Engagement","Motivation, career alignment and part-time work"),
        ("Personal context","Family support, stress and connectivity"),
    ]
    for col,(title,desc) in zip(group_cols,groups):
        with col:
            st.markdown(f'<div class="tile"><div class="tile-title">{title}</div><div class="tile-copy">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="warn"><strong>Research transparency:</strong> This application uses a synthetically generated dataset. Its evaluation scores demonstrate model behaviour on generated data and do not establish real-world predictive accuracy. Predictions require human review and must not be used alone for decisions about students.</div>', unsafe_allow_html=True)

elif page == "Individual Assessment":
    page_header("PREDICTION WORKSPACE","Individual student assessment","Enter available student indicators to estimate dropout probability.")
    st.markdown('<div class="info">Complete the fields using information available to your institution. The model uses the same input features used during training.</div>', unsafe_allow_html=True)
    st.write("")
    groups = {
        "Academic indicators":["attendance_rate","test_scores_avg","practical_skills_rating","backlogs","tenth_marks","program_enrolled"],
        "Socioeconomic and access":["family_income","financial_aid_status","location_type","distance_to_institute","internet_connectivity_issues","num_siblings","parents_education"],
        "Engagement and personal context":["career_alignment","motivation_score","family_support","stress_levels","part_time_work","teaching_quality_rating","ragging_experience","age","gender"],
    }
    values = {}
    with st.form("individual_assessment"):
        for group, fields in groups.items():
            fields = [f for f in fields if f in FEATURES]
            if not fields: continue
            st.markdown(f"#### {group}")
            cols = st.columns(2)
            for i, field in enumerate(fields):
                with cols[i%2]:
                    label = field.replace("_"," ").title()
                    if field in CAT:
                        opts = sorted(data[field].dropna().astype(str).unique().tolist()) or ["Unknown"]
                        mode = data[field].dropna().astype(str).mode()
                        default = mode.iloc[0] if not mode.empty else opts[0]
                        values[field] = st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=f"ind_{field}")
                    else:
                        nums = pd.to_numeric(data[field], errors="coerce").dropna()
                        lo = float(nums.min()) if not nums.empty else 0.0
                        hi = float(nums.max()) if not nums.empty else 100.0
                        default = float(nums.median()) if not nums.empty else lo
                        if lo == hi: hi = lo + 1
                        if field in {"age","backlogs","num_siblings"}:
                            values[field] = st.number_input(label,min_value=int(lo),max_value=int(hi),value=max(int(lo),min(int(round(default)),int(hi))),step=1,key=f"ind_{field}")
                        else:
                            values[field] = st.number_input(label,min_value=lo,max_value=hi,value=max(lo,min(default,hi)),step=.5,key=f"ind_{field}")
        submit = st.form_submit_button("Run individual assessment", type="primary", use_container_width=True)
    if submit:
        try:
            frame = pd.DataFrame([values])[FEATURES]
            show_result(values, float(predict_proba(frame)[0]))
        except Exception as exc:
            st.error("The assessment could not be completed.")
            st.exception(exc)

elif page == "Bulk Assessment":
    page_header("BATCH PREDICTION WORKSPACE","Bulk student assessment","Process multiple student records and export a structured prediction report.")
    st.markdown('<div class="info">Download the sample CSV template first. Keep the column names unchanged and provide all required input features. The target column is not required.</div>', unsafe_allow_html=True)
    st.write("")
    st.download_button("↓  Download sample CSV template",data=data[FEATURES].head(10).to_csv(index=False).encode("utf-8"),file_name="student_assessment_template.csv",mime="text/csv",type="primary")
    uploaded = st.file_uploader("Upload student records",type=["csv"])
    if uploaded is not None:
        try:
            bulk = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in bulk.columns]
            if missing:
                st.error("Missing required columns: "+", ".join(missing))
            elif bulk.empty:
                st.warning("The uploaded CSV contains no student records.")
            else:
                st.markdown("### File preview")
                st.caption(f"{len(bulk):,} records detected · {len(FEATURES)} required features")
                st.dataframe(bulk[FEATURES].head(8),use_container_width=True)
                if st.button("Generate predictions",type="primary",use_container_width=True):
                    probs = predict_proba(bulk[FEATURES].copy())
                    result = bulk.copy()
                    result["dropout_probability_percent"] = (probs*100).round(2)
                    result["predicted_outcome"] = [predict_label(p) for p in probs]
                    result["model_threshold"] = THRESHOLD
                    result["threshold_status"] = ["At or above model threshold" if p>=THRESHOLD else "Below model threshold" for p in probs]
                    st.session_state["bulk_results"] = result
                result = st.session_state.get("bulk_results")
                if result is not None:
                    st.divider()
                    st.markdown("### Assessment summary")
                    n_drop = int((result["predicted_outcome"]=="Dropout").sum())
                    a,b,c = st.columns(3)
                    a.metric("Records processed",f"{len(result):,}")
                    b.metric("At/above threshold",f"{n_drop:,}")
                    c.metric("Below threshold",f"{len(result)-n_drop:,}")
                    st.markdown("### Prediction results")
                    st.dataframe(result,use_container_width=True)
                    st.bar_chart(result["predicted_outcome"].value_counts(),color="#0d9488")
                    st.download_button("↓  Download prediction report",data=result.to_csv(index=False).encode("utf-8"),file_name="student_dropout_prediction_report.csv",mime="text/csv",type="primary")
                    st.caption("Threshold categories are prompts for supportive review, not confirmed outcomes.")
        except Exception as exc:
            st.error("Unable to process the uploaded CSV.")
            st.exception(exc)

elif page == "Model Performance":
    page_header("MODEL EVALUATION","Model performance & insights","Review the saved evaluation results from the held-out test dataset.")
    test = metrics.get("test_metrics",{})
    keys = [("Accuracy","accuracy"),("Dropout precision","precision_dropout"),("Dropout recall","recall_dropout"),("Dropout F1 score","f1_dropout"),("ROC-AUC","roc_auc"),("PR-AUC","pr_auc_average_precision")]
    cols = st.columns(3)
    for i,(label,key) in enumerate(keys):
        value = test.get(key)
        cols[i%3].metric(label,f"{float(value):.2%}" if value is not None else "Unavailable")
    st.caption("These metrics are from the synthetic dataset's held-out test split; they do not establish real-world performance.")
    st.divider()
    split = metrics.get("split",{})
    st.markdown("### Training and evaluation setup")
    a,b,c = st.columns(3)
    a.metric("Training records",f"{split.get('train_rows',0):,}")
    b.metric("Validation records",f"{split.get('validation_rows',0):,}")
    c.metric("Test records",f"{split.get('test_rows',0):,}")
    st.write(f"**Model:** XGBoost classifier  ·  **Decision threshold:** {THRESHOLD:.4f}")
    st.write("**Threshold selection:**",metrics.get("threshold_selection","Selected using validation data"))
    st.divider()
    left,right = st.columns([1.1,.9])
    with left:
        st.markdown("### Feature importance")
        if not importance.empty and {"feature","importance"}.issubset(importance.columns):
            top = importance.sort_values("importance",ascending=False).head(12)
            st.bar_chart(top.sort_values("importance").set_index("feature")[["importance"]],color="#0d9488")
            with st.expander("View complete feature importance table"):
                st.dataframe(importance.sort_values("importance",ascending=False),use_container_width=True)
        else:
            st.info("Feature importance report is unavailable.")
    with right:
        st.markdown("### Confusion matrix")
        matrix = metrics.get("confusion_matrix",[])
        labels = metrics.get("confusion_matrix_labels",["No Dropout","Dropout"])
        if matrix:
            matrix_df = pd.DataFrame(matrix,index=[f"Actual · {v}" for v in labels],columns=[f"Predicted · {v}" for v in labels])
            st.dataframe(matrix_df,use_container_width=True)
            st.caption("Rows are actual labels; columns are predicted labels.")
        else:
            st.info("Confusion matrix data is unavailable.")
    if REPORT_PATH.exists():
        with st.expander("View detailed classification report"):
            st.code(REPORT_PATH.read_text(encoding="utf-8"),language="text")
    st.markdown('<div class="warn"><strong>Interpretation note:</strong> Feature importance describes how the model uses variables; it does not establish causation. Synthetic data may create patterns that inflate scores compared with real-world data.</div>',unsafe_allow_html=True)

elif page == "Project Information":
    page_header("PROJECT DOCUMENTATION","About this project","Purpose, methodology, technology stack and research limitations.")
    st.markdown("### Project objective")
    st.write("The Early Dropout & At-Risk Student Prediction System is an academic machine-learning prototype designed to estimate dropout probability from academic, socioeconomic, engagement and personal indicators. It also presents possible support actions for human review.")
    st.markdown("### How the system works")
    steps = [
        ("01","Student indicators","Enter individual details or upload a CSV file."),
        ("02","Preprocessing pipeline","Impute missing values and encode categorical inputs."),
        ("03","XGBoost model","Estimate dropout probability using gradient-boosted decision trees."),
        ("04","Threshold decision","Apply the threshold selected using validation data."),
        ("05","Support suggestions","Display possible areas for supportive follow-up."),
    ]
    for number,title,desc in steps:
        with st.container(border=True):
            a,b = st.columns([.12,.88])
            a.markdown(f"### {number}")
            b.markdown(f"**{title}**")
            b.caption(desc)
    st.markdown("### Indicators represented")
    st.write("**Academic:** attendance rate, average test scores, practical skills, backlogs and prior marks.")
    st.write("**Socioeconomic and access:** family income, financial aid, location, travel distance, internet access and household context.")
    st.write("**Engagement and personal context:** motivation, career alignment, family support, stress, part-time work and other supplied indicators.")
    st.markdown("### Technology stack")
    tech = st.columns(3)
    for i,(name,desc) in enumerate([("Python","Core programming"),("XGBoost","Gradient-boosted trees"),("Pandas / NumPy","Data processing"),("Scikit-learn","Preprocessing and evaluation"),("Joblib","Model persistence"),("Streamlit","Web application")]):
        with tech[i%3]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(desc)
    st.markdown("### Dataset and limitations")
    st.write(f"The application currently uses {TOTAL:,} synthetically generated records and {len(FEATURES)} input features. The target is a binary dropout / no-dropout label.")
    st.warning("This is an academic research prototype, not a validated real-world student assessment system. The dataset contains synthetic records, not actual student data. Generated relationships may contribute to high evaluation scores. The test_scores_avg field is an average test-score indicator; the dataset documentation does not establish that it specifically represents formative quiz scores. Real-world use would require appropriately collected data, external validation, fairness assessment, privacy safeguards and human oversight. Predictions must never be used alone to make decisions about a student's education or academic status.")
    st.markdown("### Deployment and operation")
    st.write(
        "The application is designed to run locally with Streamlit and can also "
        "be hosted through Streamlit Community Cloud when the project repository "
        "contains the application, model files, dataset and dependency list."
    )
    st.code("streamlit run src/iti_xgboost_app.py", language="powershell")
    st.link_button(
        "Open deployed application",
        "https://early-dropout-risk-prediction-4pxpacjsupneh6an5qe6ho.streamlit.app/",
        type="primary",
        use_container_width=True,
    )
    st.markdown(
        '<div class="info"><strong>Operational checks:</strong> keep the model, '
        'metadata, dataset and report files in their expected folders; install '
        'the packages listed in requirements.txt; test individual and bulk '
        'prediction after every deployment.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Intended use")
    st.write("The intended concept is to help educators identify records that may deserve further review and supportive intervention. A prediction is not a diagnosis, a judgement about a student, or a confirmed future outcome.")

st.markdown('<div class="footer">STUDENT SUCCESS · EARLY WARNING ANALYTICS<br>Academic AI/ML prototype · XGBoost · Synthetic dataset</div>',unsafe_allow_html=True)
