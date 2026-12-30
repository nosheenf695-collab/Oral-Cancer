import os
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

st.set_page_config(page_title="Oral Cancer Risk Demo", page_icon="🩺", layout="wide")

MODEL_PATH = "oral_cancer_cnn_model.keras"
DATASET_ZIP = "archive (5).zip"
TARGET = "Oral Cancer (Diagnosis)"
DROP_COLUMNS = ["ID", TARGET]

@st.cache_resource
def load_assets():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(DATASET_ZIP):
        raise FileNotFoundError(f"Dataset file not found: {DATASET_ZIP}")

    with zipfile.ZipFile(DATASET_ZIP) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("The ZIP file does not contain a CSV file.")
        with zf.open(csv_names[0]) as f:
            df = pd.read_csv(f)

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # Match the preprocessing steps used in the supplied CNN_ORAL notebook.
    try:
        encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    except TypeError:  # Compatibility with older scikit-learn versions
        encoder = OneHotEncoder(drop="first", sparse=False, handle_unknown="ignore")
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical_cols),
        ("cat", encoder, categorical_cols),
    ])
    preprocessor.fit(X_train)
    label_encoder = LabelEncoder().fit(y_train)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    if model.input_shape[1] != preprocessor.transform(X_train.iloc[:1]).shape[1]:
        raise ValueError(
            "The model input size does not match the features generated from this dataset. "
            "Please use the model and dataset from the same training run."
        )
    return df, X, preprocessor, label_encoder, model

st.title("Oral Cancer Prediction — CNN Demo")
st.caption("Educational machine-learning project | Not a medical diagnosis")

st.warning(
    "This app is a student/research demonstration only. It cannot diagnose or rule out cancer. "
    "If you have mouth sores, patches, bleeding, pain, or swallowing difficulty, consult a qualified dentist or doctor."
)

try:
    df, X, preprocessor, label_encoder, model = load_assets()
except Exception as exc:
    st.error(f"Could not load the project files: {exc}")
    st.info(
        "Keep app.py, oral_cancer_cnn_model.keras, and archive (5).zip in the same GitHub repository folder."
    )
    st.stop()

st.write("Enter the dataset features below, then press **Run model**.")
st.info("The fields follow the columns in the dataset used by the supplied notebook.")

with st.form("prediction_form"):
    values = {}
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    left, right = st.columns(2)
    for i, col in enumerate(X.columns):
        container = left if i % 2 == 0 else right
        with container:
            if col in numeric_cols:
                series = pd.to_numeric(X[col], errors="coerce").dropna()
                default = float(series.median()) if not series.empty else 0.0
                minimum = float(series.min()) if not series.empty else 0.0
                maximum = float(series.max()) if not series.empty else max(default + 1, 1)
                if minimum == maximum:
                    maximum = minimum + 1.0
                values[col] = st.number_input(
                    col, min_value=minimum, max_value=maximum,
                    value=min(max(default, minimum), maximum), key=f"num_{col}"
                )
            else:
                options = sorted(X[col].dropna().astype(str).unique().tolist())
                if not options:
                    options = ["Unknown"]
                values[col] = st.selectbox(col, options, key=f"cat_{col}")

    submitted = st.form_submit_button("Run model", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=X.columns)
    try:
        processed = preprocessor.transform(input_df)
        cnn_input = np.asarray(processed, dtype=np.float32).reshape(1, processed.shape[1], 1)
        probability = float(np.asarray(model.predict(cnn_input, verbose=0)).reshape(-1)[0])
        predicted_index = int(probability >= 0.5)
        predicted_label = str(label_encoder.inverse_transform([predicted_index])[0])

        st.subheader("Model output")
        st.metric("Predicted dataset label", predicted_label)
        st.metric("Model score for the positive class", f"{probability * 100:.1f}%")
        st.progress(max(0.0, min(1.0, probability)))
        st.caption(
            "This percentage is the model's output score, not a person's actual cancer probability. "
            "The dataset and model may have limitations or bias."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About this project"):
    st.write(
        "The supplied notebook trains a 1D CNN on tabular dataset fields. "
        "This is not an image-upload skin/oral photo classifier. The app recreates the notebook's "
        "scaling and one-hot encoding from the supplied dataset and then loads the saved Keras model."
    )
