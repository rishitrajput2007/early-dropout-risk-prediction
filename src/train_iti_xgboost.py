from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "iti_student_dropout_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
TARGET = "dropout"
RANDOM_STATE = 42


def find_best_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put the CSV in the data folder."
        )

    print("=" * 65)
    print("ITI STUDENT DROPOUT PREDICTION - XGBOOST TRAINING")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found. Columns: {df.columns.tolist()}")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    target_values = df[TARGET].astype(str).str.strip().str.lower()
    target_map = {"no": 0, "yes": 1}
    unknown = sorted(set(target_values.unique()) - set(target_map))
    if unknown:
        raise ValueError(f"Unexpected target values: {unknown}; expected Yes/No.")

    y = target_values.map(target_map).astype(int)
    X = df.drop(columns=[TARGET]).copy()

    id_names = {"id", "student_id", "studentid", "record_id", "unnamed: 0"}
    id_columns = [c for c in X.columns if c.strip().lower() in id_names]
    if id_columns:
        print("Excluding identifier columns:", id_columns)
        X = X.drop(columns=id_columns)

    categorical_features = X.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()
    numeric_features = [c for c in X.columns if c not in categorical_features]

    for col in categorical_features:
        X[col] = X[col].astype("string").fillna("__MISSING__").astype(str)

    print(f"\nDataset shape: {df.shape}")
    print(f"Input features: {X.shape[1]}")
    print("Categorical features:", categorical_features)
    print("Numeric features:", numeric_features)
    print("\nTarget distribution:")
    print(y.map({0: "No dropout", 1: "Dropout"}).value_counts())
    print(f"\nDropout prevalence: {y.mean() * 100:.2f}%")

    # 70% training, 15% validation, 15% final test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp,
        random_state=RANDOM_STATE
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.04,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print("\nTraining XGBoost...")
    pipeline.fit(X_train, y_train)

    # Select operating threshold using validation data, not test labels.
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]
    threshold = find_best_f1_threshold(y_val, val_probabilities)
    print(f"Validation-selected F1 threshold: {threshold:.4f}")

    print("\nEvaluating held-out test set...")
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)
    precision = precision_score(y_test, test_predictions, zero_division=0)
    recall = recall_score(y_test, test_predictions, zero_division=0)
    f1 = f1_score(y_test, test_predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, test_probabilities)
    pr_auc = average_precision_score(y_test, test_probabilities)
    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])

    report = classification_report(
        y_test, test_predictions, labels=[0, 1],
        target_names=["No Dropout", "Dropout"],
        zero_division=0, digits=4
    )

    metrics = {
        "dataset": "ITI Student Dropout Synthetic Dataset",
        "dataset_rows": int(len(df)),
        "input_feature_count": int(X.shape[1]),
        "categorical_feature_count": int(len(categorical_features)),
        "numeric_feature_count": int(len(numeric_features)),
        "target_column": TARGET,
        "target_mapping": {"No": 0, "Yes": 1},
        "dropout_prevalence": float(y.mean()),
        "split": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "random_state": RANDOM_STATE
        },
        "threshold_selection": "Maximum F1 on validation split",
        "selected_threshold": threshold,
        "test_metrics": {
            "accuracy": float(accuracy),
            "precision_dropout": float(precision),
            "recall_dropout": float(recall),
            "f1_dropout": float(f1),
            "roc_auc": float(roc_auc),
            "pr_auc_average_precision": float(pr_auc)
        },
        "confusion_matrix_labels": ["No Dropout", "Dropout"],
        "confusion_matrix": cm.tolist(),
        "synthetic_data_warning": (
            "This dataset is synthetic. Test performance measures "
            "generalisation within generated data, not real-world performance."
        ),
        "feature_interpretation_warning": (
            "test_scores_avg is documented as average test scores; do not "
            "claim it is a formative quiz score without further evidence."
        )
    }

    print("\n" + "=" * 65)
    print("HELD-OUT TEST RESULTS")
    print("=" * 65)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Dropout Precision: {precision:.4f}")
    print(f"Dropout Recall:    {recall:.4f}")
    print(f"Dropout F1:        {f1:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC:            {pr_auc:.4f}")
    print(f"Threshold:         {threshold:.4f}")
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(cm)
    print("\nClassification report:")
    print(report)

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    fitted_model = pipeline.named_steps["model"]
    transformed_names = fitted_preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame({
        "feature": transformed_names,
        "importance": fitted_model.feature_importances_
    }).sort_values("importance", ascending=False)

    pipeline_path = MODEL_DIR / "iti_xgboost_pipeline.joblib"
    metadata_path = MODEL_DIR / "iti_xgboost_metadata.joblib"
    metrics_path = REPORT_DIR / "iti_xgboost_metrics.json"
    importance_path = REPORT_DIR / "iti_xgboost_feature_importance.csv"
    report_path = REPORT_DIR / "iti_xgboost_classification_report.txt"
    confusion_path = REPORT_DIR / "iti_xgboost_confusion_matrix.csv"

    joblib.dump(pipeline, pipeline_path)
    joblib.dump({
        "features": X.columns.tolist(),
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "target_column": TARGET,
        "threshold": threshold,
        "model_name": "XGBoost Classifier",
        "dataset_name": "ITI Student Dropout Synthetic Dataset",
        "synthetic_dataset": True,
        "metrics": metrics["test_metrics"]
    }, metadata_path)

    metrics_path.write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    importance_df.to_csv(importance_path, index=False)
    report_path.write_text(report, encoding="utf-8")
    pd.DataFrame(
        cm,
        index=["Actual_No_Dropout", "Actual_Dropout"],
        columns=["Predicted_No_Dropout", "Predicted_Dropout"]
    ).to_csv(confusion_path)

    print("\nSaved files:")
    for path in [
        pipeline_path, metadata_path, metrics_path,
        importance_path, report_path, confusion_path
    ]:
        print(" -", path.relative_to(BASE_DIR))
    print("\nTraining pipeline completed successfully.")


if __name__ == "__main__":
    main()
