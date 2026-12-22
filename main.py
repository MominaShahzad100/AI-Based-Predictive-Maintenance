
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("machine_failure_model.pkl")
config = joblib.load("model_config.pkl")

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.sidebar.title("⚙️ AI Maintenance")

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Prediction", "Analytics", "About Project"]
)

if page == "Home":
    st.title("AI-Based Predictive Maintenance")
    st.subheader("Intelligent Machine Failure Prediction")
    st.write("An AI-powered system to predict industrial machine failures.")
    st.info("Use the sidebar to explore the website.")

    st.subheader("Project Objectives")
    st.write("""
    - Predict machine failures.
    - Detect maintenance risks early.
    - Reduce unexpected breakdowns.
    - Improve industrial reliability.
    """)

elif page == "Prediction":
    st.title("Machine Failure Prediction")

    air = st.number_input("Air Temperature [K]", value=303.0)
    process = st.number_input("Process Temperature [K]", value=313.0)
    speed = st.number_input("Rotational Speed [rpm]", value=1200)
    torque = st.number_input("Torque [Nm]", value=60.0)
    wear = st.number_input("Tool Wear [min]", value=240)
    machine_type = st.selectbox("Machine Type", ["L", "M", "H"])

    if st.button("Predict Machine Failure"):
        data = pd.DataFrame([{
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Type_L": int(machine_type == "L"),
            "Type_M": int(machine_type == "M")
        }])

        data = data[config["features"]]
        probability = model.predict_proba(data)[0][1]

        st.metric("Failure Probability", f"{probability*100:.2f}%")
        st.progress(float(probability))

        if probability >= config["threshold"]:
            st.error("Machine Failure Risk Detected!")
            st.warning("Maintenance is recommended.")
        else:
            st.success("Machine is operating normally.")

elif page == "Analytics":
    st.title("Model Analytics")
    st.metric("Total Dataset Records", "10,000")
    st.metric("Normal Machines", "9,661")
    st.metric("Failure Cases", "339")

    results = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        "Score": [0.9807, 0.7895, 0.5882, 0.6742, 0.9596]
    })

    st.subheader("Random Forest Performance")
    st.dataframe(results, use_container_width=True)
    st.bar_chart(results.set_index("Metric"))

elif page == "About Project":
    st.title("About Our Project")
    st.write("AI-Based Predictive Maintenance predicts industrial machine failures.")

    st.subheader("Dataset")
    st.write("AI4I 2020 Predictive Maintenance Dataset")
    st.write("Total Records: 10,000")

    st.subheader("Technologies Used")
    st.write("""
    - Python
    - Machine Learning
    - Random Forest Classifier
    - Pandas
    - Scikit-learn
    - Streamlit
    """)

    st.success("AI-Based Predictive Maintenance Project")
