import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="👥", layout="wide")

st.title("👥 Employee Attrition Prediction")
st.subheader("Logistic Regression-based HR Analytics")
st.write(
    "Enter employee-related information to estimate the probability of attrition. "
    "This is an educational demonstration using the IBM HR Analytics sample dataset."
)

DATA_PATH = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TARGET = "Attrition"
DROP_COLUMNS = [TARGET, "EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
RANDOM_STATE = 42

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError("The dataset must contain an 'Attrition' target column.")
    return data

@st.cache_resource
def train_models(data):
    X = data.drop(columns=[c for c in DROP_COLUMNS if c in data.columns]).copy()
    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected values found in the Attrition column.")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    def make_pipeline():
        return Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
        ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    evaluation_model = make_pipeline()
    evaluation_model.fit(X_train, y_train)
    probabilities = evaluation_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0,
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    final_model = make_pipeline()
    final_model.fit(X, y)
    return X, final_model, metrics, cm

try:
    df = load_data()
    X, model, metrics, cm = train_models(df)
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.info("Check that the CSV file is in the same GitHub repository as app.py.")
    st.stop()

st.success(f"Dataset loaded: {len(df):,} employee records and {df.shape[1]} columns.")

tab_predict, tab_performance, tab_about = st.tabs(
    ["🔮 Predict Attrition", "📊 Model Performance", "ℹ️ About the Project"]
)

with tab_predict:
    st.markdown("### Enter employee information")
    st.caption("The form uses the same 30 input features selected in the Activity-2 notebook.")
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    with st.form("employee_prediction_form"):
        values = {}
        cols = st.columns(2)
        for i, feature in enumerate(numeric_features):
            series = X[feature].dropna()
            low = float(series.min())
            high = float(series.max())
            default = float(series.median())
            if low == high:
                values[feature] = low
            else:
                is_integer = np.all(np.isclose(series, np.round(series)))
                step = 1.0 if is_integer else max((high - low) / 100, 0.01)
                with cols[i % 2]:
                    entered = st.number_input(
                        feature, min_value=low, max_value=high,
                        value=min(max(default, low), high), step=step,
                        key=f"num_{feature}"
                    )
                values[feature] = int(entered) if is_integer else float(entered)

        for i, feature in enumerate(categorical_features):
            options = sorted(X[feature].dropna().astype(str).unique().tolist())
            default_value = str(X[feature].mode(dropna=True).iloc[0])
            default_index = options.index(default_value) if default_value in options else 0
            with cols[i % 2]:
                values[feature] = st.selectbox(
                    feature, options, index=default_index, key=f"cat_{feature}"
                )

        submitted = st.form_submit_button("Predict Employee Attrition", type="primary")

    if submitted:
        employee = pd.DataFrame([values], columns=X.columns)
        probability = float(model.predict_proba(employee)[0, 1])
        predicted = "Likely to Leave" if probability >= 0.5 else "Likely to Stay"
        st.markdown("### Prediction result")
        if probability >= 0.5:
            st.warning(f"Prediction: **{predicted}**")
        else:
            st.success(f"Prediction: **{predicted}**")
        st.metric("Estimated probability of leaving", f"{probability:.2%}")
        st.progress(probability)
        st.caption(
            "This is a model estimate, not a certainty or a decision about an individual. "
            "Use it only as an educational aid and do not make employment decisions from it."
        )

with tab_performance:
    st.markdown("### Test-set evaluation")
    st.caption("Metrics are calculated from an 80:20 stratified train-test split (random_state=42).")
    metric_cols = st.columns(3)
    for i, (name, value) in enumerate(metrics.items()):
        metric_cols[i % 3].metric(name, f"{value:.2%}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Stayed (No)", "Left (Yes)"]
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Confusion Matrix - Test Data")
    st.pyplot(fig)
    plt.close(fig)

with tab_about:
    st.markdown("""
    **Objective:** Develop a Logistic Regression model to predict whether an employee
    will stay in or leave an organisation using employee-related information.

    **Dataset:** IBM HR Analytics Employee Attrition & Performance (1,470 records, 35 columns).

    **Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn and Streamlit.

    **Method:** Data preprocessing, one-hot encoding, standard scaling, stratified 80:20
    train-test split, Logistic Regression and classification evaluation.

    **Dataset source:** [Kaggle - IBM HR Analytics Employee Attrition & Performance]
    (https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
    """)
