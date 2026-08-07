import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Microplastic AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model():
    model = YOLO("runs/detect/train/weights/best.pt")
    model.fuse()
    return model


model = load_model()

class_names = [
    "fiber",
    "fragment",
    "film",
    "pellet"
]


# =========================================================
# FUNCTIONS
# =========================================================

def image_quality(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur_value = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    brightness = np.mean(gray)

    if blur_value < 50:
        blur_status = "Poor"
    elif blur_value < 150:
        blur_status = "Average"
    else:
        blur_status = "Good"

    if brightness < 60:
        brightness_status = "Dark"
    elif brightness > 200:
        brightness_status = "Too Bright"
    else:
        brightness_status = "Good"

    return blur_value, blur_status, brightness_status


def resize_image(img, max_size=1600):

    h, w = img.shape[:2]

    if max(h, w) <= max_size:
        return img

    scale = max_size / max(h, w)

    new_width = int(w * scale)
    new_height = int(h * scale)

    return cv2.resize(
        img,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


def feret_diameter(img):

    if img is None or img.size == 0:
        return 0

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        50,
        255,
        cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 0

    largest = max(
        contours,
        key=cv2.contourArea
    )

    rect = cv2.minAreaRect(largest)

    width, height = rect[1]

    return max(width, height)


def risk_score(label, size):

    morph_score = {
        "fiber": 40,
        "fragment": 30,
        "film": 25,
        "pellet": 20
    }

    size_score = max(
        0,
        60 - size
    )

    return min(
        100,
        morph_score[label] + size_score
    )


def risk_label(score):

    if score > 75:
        return "🔴 High"

    elif score > 60:
        return "🟡 Medium"

    return "🟢 Low"


def generate_pdf(
    summary,
    image_summary,
    total,
    avg_size,
    avg_risk,
    concentration
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "Microplastic AI Detection Report",
            styles["Title"]
        )
    )

    content.append(
        Spacer(1, 20)
    )

    content.append(
        Paragraph(
            "Overall Summary",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            f"Total microplastics detected: {total}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Average particle size: {avg_size:.2f} pixels",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Average risk score: {avg_risk:.2f}/100",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Concentration: {concentration:.2f} particles/L",
            styles["Normal"]
        )
    )

    content.append(
        Spacer(1, 15)
    )

    content.append(
        Paragraph(
            "Particle Classification",
            styles["Heading2"]
        )
    )

    for label, count in summary.items():

        content.append(
            Paragraph(
                f"{label}: {count}",
                styles["Normal"]
            )
        )

    content.append(
        Spacer(1, 15)
    )

    content.append(
        Paragraph(
            "Image-wise Summary",
            styles["Heading2"]
        )
    )

    for image_name, data in image_summary.items():

        content.append(
            Paragraph(
                image_name,
                styles["Heading3"]
            )
        )

        for label, count in data.items():

            content.append(
                Paragraph(
                    f"{label}: {count}",
                    styles["Normal"]
                )
            )

        content.append(
            Spacer(1, 10)
        )

    doc.build(content)

    buffer.seek(0)

    return buffer


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🌊 Microplastic AI")

    st.markdown(
        "### AI-Powered Pollution Analysis"
    )

    st.divider()

    st.header("⚙️ Detection Settings")

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05
    )

    sample_volume = st.number_input(
        "Sample Volume (Litres)",
        min_value=0.1,
        value=1.0,
        step=0.1
    )

    st.divider()

    st.header("📁 Upload")

    uploaded_files = st.file_uploader(
        "Upload microscope images",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        accept_multiple_files=True
    )

    st.divider()

    st.info(
        "Higher confidence values reduce false detections "
        "but may remove some weak detections."
    )


# =========================================================
# HEADER
# =========================================================

st.title("🌊 Microplastic AI Dashboard")

st.markdown(
    "### AI-Powered Microplastic Detection & Risk Assessment"
)

st.markdown(
    "Detect, measure and analyze microplastic particles "
    "using computer vision and YOLO."
)


# =========================================================
# PROCESS
# =========================================================

if not uploaded_files:

    st.info(
        "👈 Upload one or more microscope images from the sidebar "
        "to start analysis."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🤖 AI Model",
            "YOLO"
        )

    with col2:
        st.metric(
            "🔬 Classes",
            "4"
        )

    with col3:
        st.metric(
            "📊 Analysis",
            "Real-time"
        )

    st.stop()


summary = {
    "fiber": 0,
    "fragment": 0,
    "film": 0,
    "pellet": 0
}

image_summary = {}

all_sizes = []
all_scores = []
all_confidences = []

image_detections = {}
annotated_images = {}
quality_results = {}


progress = st.progress(0)

status = st.empty()

total_files = len(uploaded_files)


for file_index, file in enumerate(uploaded_files):

    status.write(
        f"🔍 Analyzing {file.name}..."
    )

    image_summary[file.name] = {
        "fiber": 0,
        "fragment": 0,
        "film": 0,
        "pellet": 0
    }

    image_detections[file.name] = []

    file_bytes = np.asarray(
        bytearray(file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if img is None:
        continue

    # Image quality

    blur_value, blur_status, brightness_status = image_quality(img)

    quality_results[file.name] = {
        "blur": blur_value,
        "blur_status": blur_status,
        "brightness_status": brightness_status
    }

    # Resize for efficiency

    img = resize_image(img)

    # YOLO detection

    results = model(
        img,
        conf=confidence,
        verbose=False
    )

    if len(results) > 0:

        annotated = results[0].plot()

        annotated_images[file.name] = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

    for r in results:

        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confidences = r.boxes.conf.cpu().numpy()

        for box, cls, conf in zip(
            boxes,
            classes,
            confidences
        ):

            x1, y1, x2, y2 = map(
                int,
                box
            )

            crop = img[
                max(0, y1):max(0, y2),
                max(0, x1):max(0, x2)
            ]

            if crop.size == 0:
                continue

            class_id = int(cls)

            if class_id >= len(class_names):
                continue

            label = class_names[class_id]

            size = feret_diameter(crop)

            score = risk_score(
                label,
                size
            )

            summary[label] += 1

            image_summary[
                file.name
            ][label] += 1

            all_sizes.append(size)

            all_scores.append(score)

            all_confidences.append(
                float(conf)
            )

            image_detections[
                file.name
            ].append({

                "crop": crop,

                "label": label,

                "size": size,

                "score": score,

                "confidence": float(conf)
            })

    progress.progress(
        (file_index + 1) / total_files
    )


status.success(
    "✅ Analysis completed!"
)

progress.empty()


# =========================================================
# STATISTICS
# =========================================================

total = sum(
    summary.values()
)

if total > 0:

    avg_size = float(
        np.mean(all_sizes)
    )

    avg_risk = float(
        np.mean(all_scores)
    )

    avg_confidence = float(
        np.mean(all_confidences)
    )

else:

    avg_size = 0
    avg_risk = 0
    avg_confidence = 0


concentration = (
    total / sample_volume
)


# =========================================================
# RISK
# =========================================================

if avg_risk > 75:

    overall_risk = "🔴 HIGH"

elif avg_risk > 60:

    overall_risk = "🟡 MEDIUM"

else:

    overall_risk = "🟢 LOW"


# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Dashboard",
        "🔍 Detections",
        "📈 Analytics",
        "📄 Report"
    ]
)


# =========================================================
# DASHBOARD
# =========================================================

with tab1:

    st.subheader(
        "📊 Detection Overview"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🔬 Total Particles",
            total
        )

    with col2:

        st.metric(
            "📏 Average Size",
            f"{avg_size:.2f} px"
        )

    with col3:

        st.metric(
            "🎯 Confidence",
            f"{avg_confidence * 100:.1f}%"
        )

    with col4:

        st.metric(
            "💧 Concentration",
            f"{concentration:.2f}/L"
        )

    st.divider()

    if avg_risk > 75:

        st.error(
            f"🚨 Overall Pollution Risk: {overall_risk} | "
            f"Score: {avg_risk:.1f}/100"
        )

    elif avg_risk > 60:

        st.warning(
            f"⚠️ Overall Pollution Risk: {overall_risk} | "
            f"Score: {avg_risk:.1f}/100"
        )

    else:

        st.success(
            f"✅ Overall Pollution Risk: {overall_risk} | "
            f"Score: {avg_risk:.1f}/100"
        )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    df = pd.DataFrame(
        list(summary.items()),
        columns=[
            "Class",
            "Count"
        ]
    )

    with chart_col1:

        st.plotly_chart(
            px.bar(
                df,
                x="Class",
                y="Count",
                title="Microplastic Type Distribution",
                text="Count"
            ),
            use_container_width=True
        )

    with chart_col2:

        st.plotly_chart(
            px.pie(
                df,
                names="Class",
                values="Count",
                title="Particle Composition"
            ),
            use_container_width=True
        )


# =========================================================
# DETECTIONS
# =========================================================

with tab2:

    st.subheader(
        "🔍 AI Detection Results"
    )

    for file_name in image_detections:

        st.markdown(
            f"## 📸 {file_name}"
        )

        quality = quality_results[file_name]

        q1, q2, q3 = st.columns(3)

        with q1:

            st.metric(
                "Image Blur",
                f"{quality['blur']:.1f}"
            )

        with q2:

            st.metric(
                "Sharpness",
                quality["blur_status"]
            )

        with q3:

            st.metric(
                "Brightness",
                quality["brightness_status"]
            )

        if file_name in annotated_images:

            st.image(
                annotated_images[file_name],
                caption="YOLO Detection Results",
                use_container_width=True
            )

        detections = image_detections[
            file_name
        ]

        if not detections:

            st.warning(
                "No microplastics detected."
            )

        else:

            st.markdown(
                f"### 🔬 {len(detections)} particles detected"
            )

            cols = st.columns(4)

            for i, det in enumerate(
                detections[:12]
            ):

                with cols[i % 4]:

                    st.image(
                        cv2.cvtColor(
                            det["crop"],
                            cv2.COLOR_BGR2RGB
                        )
                    )

                    st.markdown(
                        f"**{det['label'].title()}**"
                    )

                    st.write(
                        f"📏 Size: {det['size']:.2f} px"
                    )

                    st.write(
                        f"🎯 Confidence: "
                        f"{det['confidence'] * 100:.1f}%"
                    )

                    st.write(
                        f"🚨 Risk: "
                        f"{risk_label(det['score'])}"
                    )

        st.divider()


# =========================================================
# ANALYTICS
# =========================================================

with tab3:

    st.subheader(
        "📈 Advanced Analytics"
    )

    col1, col2 = st.columns(2)

    with col1:

        size_df = pd.DataFrame(
            {
                "Size": all_sizes
            }
        )

        if not size_df.empty:

            st.plotly_chart(
                px.histogram(
                    size_df,
                    x="Size",
                    title="Particle Size Distribution"
                ),
                use_container_width=True
            )

    with col2:

        risk_categories = []

        for score in all_scores:

            if score > 75:
                risk_categories.append("High")

            elif score > 60:
                risk_categories.append("Medium")

            else:
                risk_categories.append("Low")

        risk_df = pd.DataFrame(
            {
                "Risk": risk_categories
            }
        )

        risk_counts = (
            risk_df["Risk"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk",
            "Count"
        ]

        st.plotly_chart(
            px.bar(
                risk_counts,
                x="Risk",
                y="Count",
                title="Risk Distribution",
                text="Count"
            ),
            use_container_width=True
        )

    st.divider()

    st.subheader(
        "🎯 Detection Confidence"
    )

    confidence_df = pd.DataFrame(
        {
            "Confidence":
            [
                x * 100
                for x in all_confidences
            ]
        }
    )

    if not confidence_df.empty:

        st.plotly_chart(
            px.histogram(
                confidence_df,
                x="Confidence",
                title="YOLO Confidence Distribution",
                labels={
                    "Confidence":
                    "Confidence (%)"
                }
            ),
            use_container_width=True
        )

    st.divider()

    st.subheader(
        "📋 Detection Summary"
    )

    summary_table = pd.DataFrame(
        {
            "Class": summary.keys(),
            "Count": summary.values()
        }
    )

    summary_table["Percentage"] = (
        summary_table["Count"]
        / max(total, 1)
        * 100
    )

    summary_table[
        "Percentage"
    ] = summary_table[
        "Percentage"
    ].round(2)

    st.dataframe(
        summary_table,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# REPORT
# =========================================================

with tab4:

    st.subheader(
        "📄 Microplastic Analysis Report"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "### 📊 Overall Results"
        )

        st.write(
            f"**Total Particles:** {total}"
        )

        st.write(
            f"**Average Size:** "
            f"{avg_size:.2f} pixels"
        )

        st.write(
            f"**Average Risk:** "
            f"{avg_risk:.2f}/100"
        )

        st.write(
            f"**Average Confidence:** "
            f"{avg_confidence * 100:.2f}%"
        )

        st.write(
            f"**Concentration:** "
            f"{concentration:.2f} particles/L"
        )

        st.write(
            f"**Overall Risk:** "
            f"{overall_risk}"
        )

    with col2:

        st.markdown(
            "### 🔬 Classification"
        )

        for label, count in summary.items():

            st.write(
                f"**{label.title()}:** {count}"
            )

    st.divider()

    pdf_file = generate_pdf(
        summary,
        image_summary,
        total,
        avg_size,
        avg_risk,
        concentration
    )

    st.download_button(
        label="📥 Download PDF Report",
        data=pdf_file,
        file_name="microplastic_analysis_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    st.success(
        "Your analysis report is ready."
    )