from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Student Success | Early Warning Dashboard", page_icon="🎓", layout="wide")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "iti_student_dropout_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "iti_xgboost_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "iti_xgboost_metadata.joblib"
METRICS_PATH = BASE_DIR / "reports" / "iti_xgboost_metrics.json"
IMPORTANCE_PATH = BASE_DIR / "reports" / "iti_xgboost_feature_importance.csv"
REPORT_PATH = BASE_DIR / "reports" / "iti_xgboost_classification_report.txt"

# Colours come from .streamlit/config.toml. This CSS only styles our own HTML
# and inherits the theme's text colour, so it works in light and dark.
st.markdown("""
<style>
.block-container{max-width:1280px;padding-top:3.5rem}
.hero{background:linear-gradient(115deg,#29254c,#4b3e91 60%,#6a59de);border-radius:20px;padding:2rem 2.2rem;margin-bottom:1.4rem}
.hero h1,.hero p{color:#fff!important}
.hero h1{line-height:1.12;padding:0 0 .7rem}
.tile,.info,.warn{border:1px solid rgba(128,120,200,.35);border-radius:14px;padding:1rem 1.1rem;background:rgba(108,95,240,.08);line-height:1.55;margin-bottom:.6rem}
.tile{min-height:130px}
.warn{background:rgba(230,160,30,.12);border-color:rgba(230,160,30,.45)}
.footer{text-align:center;opacity:.7;font-size:.78rem;padding-top:1.5rem}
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

def page_header(title, description):
    st.title(title)
    st.caption(description)

def style_chart(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, theme="streamlit", width="stretch")

def show_result(student, probability):
    label = predict_label(probability)
    left, right = st.columns([1, 1])
    with left:
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#7669f0"},
                   "threshold": {"line": {"color": "#f59e0b", "width": 4}, "value": THRESHOLD * 100}}))
        style_chart(gauge, 260)
        st.caption(f"Orange marker: model threshold ({THRESHOLD:.1%})")
    with right:
        st.metric("Model classification", label, border=True)
        if label == "Dropout":
            st.warning("At or above the model threshold. Review the student's circumstances and consider supportive follow-up.")
        else:
            st.success("Below the model threshold. Continue routine academic monitoring.")
        st.caption("This is a model estimate, not a confirmed student outcome.")
    st.subheader("Suggested support actions")
    st.caption("Simple rules applied to the entered values. They do not explain the model's prediction.")
    actions = support_actions(student)
    for title, message in actions:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(message)
    report = "\n".join(["STUDENT ASSESSMENT REPORT (research prototype, synthetic training data)",
        f"Estimated dropout probability: {probability:.1%}", f"Classification: {label}",
        f"Threshold: {THRESHOLD:.4f}", "", "Inputs:"] + [f"- {k}: {student[k]}" for k in FEATURES]
        + ["", "Suggested support actions (rule based):"] + [f"- {t}: {m}" for t, m in actions]
        + ["", "Requires human review. Not for decisions about a student on its own."])
    st.download_button("Download assessment report", report, "assessment_report.txt", "text/plain", on_click="ignore")

def set_theme(mode):
    # Streamlit has no Python call for this. It stores the choice in the browser
    # (tested on streamlit 1.69), so write it there and reload the page.
    st.query_params["page"] = st.session_state.get("nav", "Overview")
    st.html(f"""<script>
    localStorage.setItem("stActiveTheme-" + window.location.pathname + "-v2", JSON.stringify("{mode}"));
    window.location.reload();
    </script>""", unsafe_allow_javascript=True)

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
    st.caption("WORKSPACE")
    PAGES = ["Overview","Individual Assessment","Bulk Assessment","Model Performance","Project Information","History","Settings","Help"]
    if "nav" not in st.session_state:
        wanted = st.query_params.get("page")
        st.session_state["nav"] = wanted if wanted in PAGES else "Overview"
    page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                    format_func=lambda x: {"Overview":"⌂   Overview","Individual Assessment":"◎   Individual Assessment","Bulk Assessment":"▤   Bulk Assessment","Model Performance":"▥   Model Performance","Project Information":"ⓘ   Project Information","History":"↺   History","Settings":"⚙   Settings","Help":"?   Help"}.get(x,x))
    dark = st.context.theme.type == "dark"
    if st.button("☀️ Light mode" if dark else "🌙 Dark mode", width="stretch"):
        set_theme("Light" if dark else "Dark")
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.markdown('<span style="background:#164d4b;color:#9ce8dc;padding:5px 9px;border-radius:20px;font-size:.74rem;font-weight:700">● XGBoost pipeline loaded</span>', unsafe_allow_html=True)
    st.write("")
    st.caption(f"Input indicators · {len(FEATURES)}")
    st.caption(f"Decision threshold · {THRESHOLD:.4f}")
    st.markdown("---")
    st.caption("Academic research prototype")
    st.caption("Synthetic dataset · Not for consequential decisions")

if page == "Overview":
    st.markdown(f"""
    <div class="hero">
            <h1>Early support starts<br>with better insight.</h1>
      <p>Explore student indicators, estimate dropout probability and identify records that may benefit from timely academic or personal support.</p>
                      </div>
    """, unsafe_allow_html=True)

    st.subheader("Student analytics")
    st.caption("From the synthetic training dataset. These are not live institutional counts.")
    test_metrics = metrics.get("test_metrics", {})
    roc = test_metrics.get("roc_auc")
    dropout_pct = DROPOUTS / TOTAL if TOTAL else 0
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Student records", f"{TOTAL:,}", border=True, help="Synthetic records")
    k2.metric("Dropout-labelled", f"{DROPOUTS:,}", border=True, help=f"{dropout_pct:.1%} of records")
    k3.metric("No-dropout labelled", f"{NON_DROPOUTS:,}", border=True, help=f"{1-dropout_pct:.1%} of records")
    k4.metric("Test ROC-AUC", f"{float(roc):.1%}" if roc is not None else "N/A", border=True, help="Held-out test split")

    st.write("")
    left,right = st.columns([1.55,1])
    with left:
        st.markdown("### Dataset outcome distribution")
        outcome = data[TARGET].astype(str).value_counts().rename_axis("Outcome").reset_index(name="Students")
        fig = px.pie(outcome, names="Outcome", values="Students", hole=.62, color="Outcome",
                     color_discrete_map={"No": "#14b8a6", "Yes": "#7669f0"})
        fig.update_traces(textinfo="label+percent+value")
        style_chart(fig, 300)
        st.caption("Counts reflect the labels in the supplied synthetic dataset.")
    with right:
        st.markdown("### Model snapshot")
        m1,m2 = st.columns(2)
        precision = test_metrics.get("precision_dropout")
        recall = test_metrics.get("recall_dropout")
        m1.metric("Dropout precision", f"{float(precision):.1%}" if precision is not None else "N/A", border=True)
        m2.metric("Dropout recall", f"{float(recall):.1%}" if recall is not None else "N/A", border=True)
        st.markdown('<div class="info"><strong>Decision threshold</strong><br>' + f'{THRESHOLD:.1%}' + '<br><span style="font-size:.8rem">Selected using the validation split.</span></div>', unsafe_allow_html=True)
        st.write("")
        st.button("View model performance →", width="stretch", on_click=navigate, args=("Model Performance",))

    st.write("")
    st.subheader("Your workspace")
    x,y,z = st.columns(3)
    with x:
        st.markdown('<div class="tile"><div style="font-weight:800">Individual assessment</div><div style="opacity:.8">Enter one student profile and review the estimated probability with suggested support actions.</div></div>', unsafe_allow_html=True)
        st.button("Assess a student", type="primary", width="stretch", on_click=navigate, args=("Individual Assessment",))
    with y:
        st.markdown('<div class="tile"><div style="font-weight:800">Bulk assessment</div><div style="opacity:.8">Upload a student CSV, process multiple records and export the prediction report.</div></div>', unsafe_allow_html=True)
        st.button("Upload student data", width="stretch", on_click=navigate, args=("Bulk Assessment",))
    with z:
        st.markdown('<div class="tile"><div style="font-weight:800">Model insights</div><div style="opacity:.8">Inspect evaluation metrics, feature importance and the confusion matrix.</div></div>', unsafe_allow_html=True)
        st.button("Explore model", width="stretch", on_click=navigate, args=("Model Performance",))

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
            st.markdown(f'<div class="tile"><div style="font-weight:800">{title}</div><div style="opacity:.8">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="warn"><strong>Research transparency:</strong> This application uses a synthetically generated dataset. Its evaluation scores demonstrate model behaviour on generated data and do not establish real-world predictive accuracy. Predictions require human review and must not be used alone for decisions about students.</div>', unsafe_allow_html=True)

elif page == "Individual Assessment":
    page_header("Individual student assessment","Enter available student indicators to estimate dropout probability.")
    st.markdown('<div class="info">Complete the fields using information available to your institution. The model uses the same input features used during training.</div>', unsafe_allow_html=True)
    st.write("")
    groups = {
        "Academic indicators":["attendance_rate","test_scores_avg","practical_skills_rating","backlogs","tenth_marks","program_enrolled"],
        "Socioeconomic and access":["family_income","financial_aid_status","location_type","distance_to_institute","internet_connectivity_issues","num_siblings","parents_education"],
        "Engagement and personal context":["career_alignment","motivation_score","family_support","stress_levels","part_time_work","teaching_quality_rating","ragging_experience","age","gender"],
    }
    LABELS = {"attendance_rate":"Attendance (%)","test_scores_avg":"Average test score","tenth_marks":"10th standard marks",
              "distance_to_institute":"Distance to institute","num_siblings":"Number of siblings","motivation_score":"Motivation (1 to 10)",
              "teaching_quality_rating":"Teaching quality (1 to 10)","practical_skills_rating":"Practical skills rating"}
    values = {}
    with st.form("individual_assessment"):
        for group, fields in groups.items():
            fields = [f for f in fields if f in FEATURES]
            if not fields: continue
            st.markdown(f"#### {group}")
            cols = st.columns(2)
            for i, field in enumerate(fields):
                with cols[i%2]:
                    label = LABELS.get(field, field.replace("_"," ").capitalize())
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
        submit = st.form_submit_button("Run individual assessment", type="primary", width="stretch")
    if submit:
        try:
            frame = pd.DataFrame([values])[FEATURES]
            st.session_state["single"] = (dict(values), float(predict_proba(frame)[0]))
            p_new = st.session_state["single"][1]
            st.session_state.setdefault("history", []).append(
                {"dropout_probability_percent": round(p_new*100, 2), "predicted_outcome": predict_label(p_new), **values})
        except Exception as exc:
            st.error("The assessment could not be completed.")
            st.exception(exc)
    if "single" in st.session_state:
        st.caption("Result for the last submitted values.")
        show_result(*st.session_state["single"])

elif page == "Bulk Assessment":
    page_header("Bulk student assessment","Process multiple student records and export a structured prediction report.")
    st.markdown('<div class="info">Download the sample CSV template first. Keep the column names unchanged and provide all required input features. The target column is not required.</div>', unsafe_allow_html=True)
    st.write("")
    st.download_button("↓  Download sample CSV template",data=data[FEATURES].head(10).to_csv(index=False).encode("utf-8"),file_name="student_assessment_template.csv",mime="text/csv",type="primary")
    uploaded = st.file_uploader("Upload student records",type=["csv"])
    if uploaded is not None:
        try:
            bulk = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in bulk.columns]
            bad = [] if missing else [f for f in NUM if (pd.to_numeric(bulk[f], errors="coerce").isna() & bulk[f].notna()).any()]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            elif bulk.empty:
                st.warning("The uploaded CSV contains no student records.")
            elif bad:
                st.error("These columns contain text where numbers are needed: " + ", ".join(bad))
            else:
                blanks = int(bulk[FEATURES].isna().sum().sum())
                if blanks:
                    st.warning(f"{blanks} blank cells will be filled by the model's imputer.")
                unseen = [f for f in CAT if not set(bulk[f].dropna().astype(str)) <= set(data[f].astype(str))]
                outside = [f for f in NUM if ((pd.to_numeric(bulk[f]) < data[f].min()) | (pd.to_numeric(bulk[f]) > data[f].max())).any()]
                if unseen or outside:
                    st.warning("Values not seen in training, so treat results with caution: " + ", ".join(unseen + outside))
                st.subheader("File preview")
                st.caption(f"{len(bulk):,} records detected")
                st.dataframe(bulk.head(st.session_state.get("preview_rows", 8)), width="stretch")
                if st.button("Generate predictions", type="primary", width="stretch"):
                    probs = predict_proba(bulk[FEATURES].copy())
                    result = bulk.copy()
                    result.insert(0, "row_number", range(1, len(result) + 1))
                    result.insert(1, "dropout_probability_percent", (probs*100).round(2))
                    result.insert(2, "predicted_outcome", [predict_label(p) for p in probs])
                    result["model_threshold"] = THRESHOLD
                    st.session_state["bulk_results"] = (uploaded.file_id, result)
                saved = st.session_state.get("bulk_results")
                if saved and saved[0] == uploaded.file_id:
                    result = saved[1]
                    n_drop = int((result["predicted_outcome"] == "Dropout").sum())
                    st.subheader("Assessment summary")
                    a, b, c = st.columns(3)
                    a.metric("Records processed", f"{len(result):,}", border=True)
                    b.metric("Need further review", f"{n_drop:,}", border=True)
                    c.metric("Below threshold", f"{len(result)-n_drop:,}", border=True)
                    fig = px.histogram(result, x="dropout_probability_percent", nbins=20, color_discrete_sequence=["#7669f0"],
                                       labels={"dropout_probability_percent": "Dropout probability (%)"})
                    fig.add_vline(x=THRESHOLD*100, line_dash="dash", line_color="#f59e0b")
                    style_chart(fig, 260)
                    st.subheader("Prediction results")
                    f1, f2, f3 = st.columns(3)
                    outcomes = f1.multiselect("Predicted outcome", ["Dropout", "No Dropout"], ["Dropout", "No Dropout"])
                    low, high = f2.slider("Probability range (%)", 0, 100, (0, 100))
                    row = f3.text_input("Find row number")
                    view = result[result["predicted_outcome"].isin(outcomes) & result["dropout_probability_percent"].between(low, high)]
                    if row.strip():
                        view = view[view["row_number"].astype(str) == row.strip()]
                    view = view.sort_values("dropout_probability_percent", ascending=False)
                    st.dataframe(view, width="stretch", hide_index=True, column_config={
                        "dropout_probability_percent": st.column_config.ProgressColumn("Dropout probability", min_value=0, max_value=100, format="%.1f%%")})
                    d1, d2 = st.columns(2)
                    d1.download_button("Download full report", result.to_csv(index=False).encode(), "student_dropout_prediction_report.csv", "text/csv", type="primary", on_click="ignore")
                    d2.download_button("Download filtered rows", view.to_csv(index=False).encode(), "filtered_predictions.csv", "text/csv", on_click="ignore")
        except Exception as exc:
            st.error("Unable to process the uploaded CSV.")
            st.exception(exc)

elif page == "Model Performance":
    page_header("Model performance & insights","Review the saved evaluation results from the held-out test dataset.")
    test = metrics.get("test_metrics",{})
    keys = [("Accuracy","accuracy"),("Dropout precision","precision_dropout"),("Dropout recall","recall_dropout"),("Dropout F1 score","f1_dropout"),("ROC-AUC","roc_auc"),("PR-AUC","pr_auc_average_precision")]
    cols = st.columns(3)
    for i,(label,key) in enumerate(keys):
        value = test.get(key)
        cols[i%3].metric(label,f"{float(value):.2%}" if value is not None else "Unavailable", border=True)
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
            style_chart(px.bar(top.sort_values("importance").assign(feature=lambda d: d["feature"].str.replace(r"^(numeric|categorical)__", "", regex=True).str.replace("_", " ")), x="importance", y="feature", orientation="h",
                               color_discrete_sequence=["#14b8a6"]), 420)
            with st.expander("View complete feature importance table"):
                st.dataframe(importance.sort_values("importance",ascending=False),width="stretch")
        else:
            st.info("Feature importance report is unavailable.")
    with right:
        st.markdown("### Confusion matrix")
        matrix = metrics.get("confusion_matrix",[])
        labels = metrics.get("confusion_matrix_labels",["No Dropout","Dropout"])
        if matrix:
            matrix_df = pd.DataFrame(matrix,index=[f"Actual · {v}" for v in labels],columns=[f"Predicted · {v}" for v in labels])
            fig = px.imshow(matrix_df, text_auto=True, color_continuous_scale=["#2f2a68", "#7669f0"])
            fig.update_coloraxes(showscale=False)
            fig.update_traces(textfont_color="white")
            style_chart(fig, 420)
            st.caption("Rows are actual labels; columns are predicted labels.")
        else:
            st.info("Confusion matrix data is unavailable.")
    if REPORT_PATH.exists():
        with st.expander("View detailed classification report"):
            st.code(REPORT_PATH.read_text(encoding="utf-8"),language="text")
    st.markdown('<div class="warn"><strong>Interpretation note:</strong> Feature importance describes how the model uses variables; it does not establish causation. Synthetic data may create patterns that inflate scores compared with real-world data.</div>',unsafe_allow_html=True)

elif page == "Project Information":
    page_header("About this project","Purpose, methodology, technology stack and research limitations.")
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
        width="stretch",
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

elif page == "History":
    page_header("Assessment history", "Individual assessments run in this browser session. Reloading or changing theme clears it.")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No assessments yet. Run one from Individual Assessment.")
    else:
        table = pd.DataFrame(history)
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Download history", table.to_csv(index=False).encode(), "assessment_history.csv", "text/csv", on_click="ignore")

elif page == "Settings":
    page_header("Settings", "Appearance, display preferences and session data.")
    with st.container(border=True):
        st.subheader("Appearance")
        st.caption("Changing the theme reloads the page and clears this session's results and history.")
        for col, (text, mode) in zip(st.columns(3), [("Light", "Light"), ("Dark", "Dark"), ("Match system", "System")]):
            if col.button(text, width="stretch", key=f"theme_{mode}"):
                set_theme(mode)
    with st.container(border=True):
        st.subheader("Display")
        rows = st.slider("Rows in bulk file preview", 5, 50, st.session_state.get("preview_rows", 8))
        st.session_state["preview_rows"] = rows
    with st.container(border=True):
        st.subheader("Session data")
        if st.button("Clear results and history"):
            for k in ("single", "history", "bulk_results"):
                st.session_state.pop(k, None)
            st.success("Session results cleared.")

elif page == "Help":
    page_header("Help", "Common questions about using the dashboard.")
    for question, answer in [
        ("How do I assess one student?", "Open Individual Assessment, fill in the fields and run the assessment."),
        ("What should my CSV contain?", "Use the template on Bulk Assessment and keep its column names."),
        ("What does the threshold mean?", f"Probabilities of {THRESHOLD:.1%} or higher are classified as Dropout."),
        ("Can I rely on a prediction?", "No. This is a research prototype trained on synthetic data, so every result needs human review."),
    ]:
        with st.expander(question):
            st.write(answer)

st.markdown('<div class="footer">STUDENT SUCCESS · EARLY WARNING ANALYTICS<br>Academic AI/ML prototype · XGBoost · Synthetic dataset</div>',unsafe_allow_html=True)
