
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "machineguard_model.pkl"

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ MachineGuard AI")
st.subheader("Predictive Maintenance Dashboard")

st.write(
    "Enter machine sensor readings to estimate the model's failure-risk score. "
    "This is an educational prototype, not a safety-critical monitoring tool."
)

@st.cache_resource
def load_saved_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

saved = load_saved_model()

if saved is None:
    st.error(
        "Trained model not found. Run `python download_data.py` "
        "and then `python src/train.py` first."
    )
    st.stop()

model = saved["model"]
threshold = float(saved["threshold"])

# Machine sensor inputs
st.sidebar.header("Machine sensor inputs")

machine_type = st.sidebar.selectbox(
    "Machine type", ["L", "M", "H"]
)

air_temp = st.sidebar.number_input(
    "Air temperature (K)",
    min_value=290.0,
    max_value=310.0,
    value=300.0,
    step=0.1
)

process_temp = st.sidebar.number_input(
    "Process temperature (K)",
    min_value=295.0,
    max_value=320.0,
    value=310.0,
    step=0.1
)

rpm = st.sidebar.number_input(
    "Rotational speed (rpm)",
    min_value=500,
    max_value=4000,
    value=1500,
    step=10
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=100.0,
    value=40.0,
    step=0.1
)

tool_wear = st.sidebar.number_input(
    "Tool wear (min)",
    min_value=0,
    max_value=300,
    value=100,
    step=1
)

# Dashboard metrics
col1, col2 = st.columns(2)

with col1:
    st.metric("Model decision threshold", f"{threshold:.1%}")

with col2:
    st.metric("Selected machine type", machine_type)

# Prediction
if st.button("Predict machine risk", type="primary"):

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature": air_temp,
        "Process temperature": process_temp,
        "Rotational speed": rpm,
        "Torque": torque,
        "Tool wear": tool_wear
    }])

    score = float(model.predict_proba(input_data)[0, 1])

    predicted_failure = score >= threshold

    st.divider()
    st.subheader("Prediction result")

    st.metric(
        "Model-estimated failure score",
        f"{score:.2%}"
    )

    st.progress(min(max(score, 0.0), 1.0))

    if predicted_failure:
        st.error(
            "Elevated model-estimated risk. Consider having the machine "
            "inspected by a qualified maintenance technician."
        )
    else:
        st.success(
            "The model did not flag this reading at the selected threshold. "
            "Continue routine monitoring and scheduled maintenance."
        )

    st.caption(
        "The score is not a calibrated real-world probability. "
        "A low score does not guarantee that a machine is safe."
    )

    st.subheader("Submitted sensor readings")
    st.dataframe(input_data, use_container_width=True)

with st.expander("About this project"):
    st.write(
        "MachineGuard uses the UCI AI4I 2020 synthetic predictive-maintenance "
        "dataset. The model is trained on historical labelled examples and "
        "cannot replace professional inspection."
    )