import streamlit as st
import pandas as pd
import joblib
import os

st.title("Credit Card Fraud Detection Demo")

st.write("Upload a CSV file with transaction data to get fraud predictions.")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Sample of uploaded data:")
    st.dataframe(df.head())

    # Discover latest exported model artifacts in models directory
    model_dir = "models"
    try:
        all_files = os.listdir(model_dir)
        st.write(f"Files in models directory: {all_files}")
        model_files = [f for f in all_files if f.endswith(".joblib") and "ensemble" in f]
        scaler_files = [f for f in all_files if f.endswith(".joblib") and "scaler" in f]
        st.write(f"Model files found: {model_files}")
        st.write(f"Scaler files found: {scaler_files}")
        if not model_files or not scaler_files:
            st.error("No model or scaler found in models. Run the pipeline first to export artifacts.")
        else:
            latest_model = sorted(model_files)[-1]
            latest_scaler = sorted(scaler_files)[-1]
            st.success(f"Using model: {latest_model}, scaler: {latest_scaler}")
            model = joblib.load(os.path.join(model_dir, latest_model))
            scaler = joblib.load(os.path.join(model_dir, latest_scaler))
            X = df.drop(columns=[col for col in ["Class", "label", "target"] if col in df.columns], errors="ignore")
            try:
                X_scaled = scaler.transform(X)
                preds = model.predict(X_scaled)
                df["Prediction"] = preds
                st.write("Prediction Results:")
                st.dataframe(df)
                st.download_button("Download Results as CSV", df.to_csv(index=False), "predictions.csv")
            except Exception as e:
                st.error(f"Error during prediction: {e}")
    except Exception as e:
        st.error(f"Error accessing models directory: {e}")
else:
    st.info("Awaiting CSV file upload.")
