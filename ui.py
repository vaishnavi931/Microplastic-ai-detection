import streamlit as st
import numpy as np
import cv2
from PIL import Image
import pandas as pd

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="Microplastic Morphology Classifier", layout="wide")

st.title("🌊 Microplastic Morphology Classifier")
st.write("Marine Ecosystem Protection & Water Quality Monitoring")

# -------------------------------
# MOCK MODEL (Replace with your trained model)
# -------------------------------
CLASSES = ["Fiber", "Fragment", "Film", "Pellet"]

def predict_image(image):
    """
    Replace this with your trained model prediction
    """
    pred_class = np.random.choice(CLASSES)
    confidence = np.random.uniform(0.7, 0.99)
    return pred_class, confidence


# -------------------------------
# SIZE ESTIMATION (OpenCV)
# -------------------------------
def estimate_size(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_diameter = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        diameter = max(w, h)
        if diameter > max_diameter:
            max_diameter = diameter

    # Convert pixels → micrometers (assume calibration factor)
    micron_per_pixel = 2  # 🔥 change based on your setup
    size_um = max_diameter * micron_per_pixel

    return size_um


# -------------------------------
# RISK SCORE
# -------------------------------
def calculate_risk(morphology, size):
    weights = {
        "Fiber": 1.0,
        "Fragment": 0.7,
        "Film": 0.5,
        "Pellet": 0.3
    }

    size_factor = max(0, 1 - (size / 5000))  # smaller = higher risk
    risk_score = weights[morphology] * size_factor * 100

    return round(risk_score, 2)


# -------------------------------
# GRAD-CAM PLACEHOLDER
# -------------------------------
def generate_heatmap(image):
    heatmap = cv2.applyColorMap(image, cv2.COLORMAP_JET)
    return heatmap


# -------------------------------
# UI - FILE UPLOAD
# -------------------------------
st.sidebar.header("Upload Images")

uploaded_files = st.sidebar.file_uploader(
    "Upload one or multiple images",
    type=["jpg", "png"],
    accept_multiple_files=True
)

# -------------------------------
# PROCESS IMAGES
# -------------------------------
results = []

if uploaded_files:

    for file in uploaded_files:
        image = Image.open(file)
        image_np = np.array(image)

        st.subheader(f"📸 {file.name}")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original Image", use_column_width=True)

        # Prediction
        pred_class, confidence = predict_image(image_np)

        # Size estimation
        size = estimate_size(image_np)

        # Risk score
        risk = calculate_risk(pred_class, size)

        # Heatmap
        heatmap = generate_heatmap(image_np)

        with col2:
            st.image(heatmap, caption="Confidence Heatmap", use_column_width=True)

        # Display results
        st.markdown(f"""
        **Prediction:** {pred_class}  
        **Confidence:** {confidence:.2f}  
        **Estimated Size:** {size:.2f} µm  
        **Ecological Threat Index:** {risk}/100  
        """)

        results.append({
            "Image": file.name,
            "Class": pred_class,
            "Confidence": confidence,
            "Size (µm)": size,
            "Risk Score": risk
        })

# -------------------------------
# BATCH SUMMARY
# -------------------------------
if results:
    st.header("📊 Batch Summary")

    df = pd.DataFrame(results)
    st.dataframe(df)

    most_common = df["Class"].value_counts().idxmax()
    st.success(f"Most Abundant Type: **{most_common}**")

    # Download CSV
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download Report", csv, "report.csv", "text/csv")
