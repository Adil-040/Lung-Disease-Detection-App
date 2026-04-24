# ============================================================
#  LUNG DISEASE AI — MAIN APPLICATION
#  AI-Powered Chest X-Ray Diagnosis with Explainable Grad-CAM
#  ──────────────────────────────────────────────────────────
#  Features:
#  • Futuristic glassmorphism UI with animated gradient blobs
#  • ResNet-101 deep learning model with CLAHE preprocessing
#  • Lung-masked Grad-CAM heatmaps
#  • Smart medical chatbot
#  • Hospital-grade PDF report generation
#  • Dashboard analytics
# ============================================================

import streamlit as st
import numpy as np
from PIL import Image
from datetime import datetime

# ── Local modules ──
from src.ui_components import (
    inject_premium_css,
    render_hero_header,
    render_prediction_result,
    render_confidence_bars,
    render_disease_info,
    render_sidebar_header,
    render_footer,
    metric_card,
    glass_card,
)
from src.model_engine import load_model, GradCAM, full_prediction_pipeline, CLASSES
from src.chatbot import MedicalChatbot
from src.report_generator import generate_professional_report


# ═══════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════
st.set_page_config(
    page_title="Lung Disease AI — Deep Learning Diagnosis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════
#  INJECT PREMIUM CSS
# ═══════════════════════════════════════════
inject_premium_css()


# ═══════════════════════════════════════════
#  SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════
defaults = {
    "name": "", "age": 30, "gender": "Male", "symptoms": "",
    "image": None, "display_image": None,
    "pred_class": None, "confidence": None,
    "gradcam_overlay": None, "heatmap_colored": None, "comparison": None,
    "all_predictions": None,
    "scan_history": [], "total_scans": 0,
    "disease_counts": {c: 0 for c in CLASSES},
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ═══════════════════════════════════════════
#  LOAD MODEL (Cached — loads only once)
# ═══════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def init_model():
    model = load_model()
    gradcam = GradCAM(model)
    return model, gradcam

@st.cache_resource(show_spinner=False)
def init_chatbot():
    return MedicalChatbot()

model, gradcam = init_model()
bot = init_chatbot()


# ═══════════════════════════════════════════
#  SIDEBAR — AI MEDICAL CHATBOT
# ═══════════════════════════════════════════
with st.sidebar:
    render_sidebar_header()

    # Chat history init
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            ("assistant", "Hello! 👋 I'm your AI Medical Assistant. Ask me anything about lung diseases, X-ray diagnosis, symptoms, or how this system works!")
        ]

    # Suggested questions
    st.markdown("""
    <div style="
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        color: #6b6b8a;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    ">💡 Suggested Questions</div>
    """, unsafe_allow_html=True)

    suggestions = bot.get_suggested_questions()
    cols = st.columns(2)
    for i, q in enumerate(suggestions[:4]):
        with cols[i % 2]:
            if st.button(q, key=f"sq_{i}", use_container_width=True):
                reply = bot.ask(q)
                st.session_state.chat_messages.append(("user", q))
                st.session_state.chat_messages.append(("assistant", reply))
                st.rerun()

    st.markdown("---")

    # Chat display
    chat_container = st.container(height=350)
    with chat_container:
        for role, msg in st.session_state.chat_messages:
            with st.chat_message(role):
                st.markdown(msg)

    # Chat input
    if user_q := st.chat_input("Ask about lung diseases...", key="chat_input"):
        reply = bot.ask(user_q)
        st.session_state.chat_messages.append(("user", user_q))
        st.session_state.chat_messages.append(("assistant", reply))
        st.rerun()

    # Clear chat
    if st.button("🗑 Clear Chat", key="clear_chat", use_container_width=True):
        st.session_state.chat_messages = [
            ("assistant", "Chat cleared! 🔄 Ask me anything about lung diseases.")
        ]
        bot.clear_history()
        st.rerun()


# ═══════════════════════════════════════════
#  MAIN CONTENT AREA
# ═══════════════════════════════════════════
render_hero_header()

# ── Dashboard Metrics ──
m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("🔬", "Total Scans", str(st.session_state.total_scans), "#6c63ff")
with m2:
    detected = sum(v for k, v in st.session_state.disease_counts.items() if k != "Normal")
    metric_card("⚠️", "Diseases Found", str(detected), "#ff6b6b")
with m3:
    normal_count = st.session_state.disease_counts.get("Normal", 0)
    metric_card("✅", "Normal Scans", str(normal_count), "#00d4aa")
with m4:
    metric_card("🧠", "AI Model", "ResNet-101", "#e040fb")

st.markdown("<div style='height: 1.5rem'></div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════
#  TABS — Analyze / Results / History
# ═══════════════════════════════════════════
tab_analyze, tab_results, tab_about = st.tabs(["🔍 Analyze X-ray", "📊 Results", "ℹ️ About"])


# ── TAB 1: ANALYZE ──
with tab_analyze:
    st.markdown("""
    <div style="
        font-family: 'Outfit', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #e8e8f0;
        margin-bottom: 0.5rem;
    ">📋 Patient Information & X-ray Upload</div>
    <div style="
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        color: #6b6b8a;
        margin-bottom: 1rem;
    ">Fill in the patient details and upload a chest X-ray for AI-powered analysis.</div>
    """, unsafe_allow_html=True)

    with st.form("patient_form", clear_on_submit=False):
        col_a, col_b = st.columns(2)
        with col_a:
            name = st.text_input("👤 Patient Name", placeholder="Enter patient full name")
            age = st.number_input("🎂 Age", min_value=1, max_value=120, value=30)
        with col_b:
            gender = st.selectbox("⚧ Gender", ["Male", "Female", "Other"])
            symptoms = st.text_input("🩺 Symptoms", placeholder="e.g. cough, fever, breathlessness")

        st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

        file = st.file_uploader(
            "📤 Upload Chest X-ray Image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear posteroanterior (PA) chest X-ray in JPG or PNG format."
        )

        submitted = st.form_submit_button("🚀 Analyze with AI", use_container_width=True)

    # ── Run prediction ──
    if submitted and file:
        with st.spinner(""):
            # Show custom loading animation
            loading_placeholder = st.empty()
            loading_placeholder.markdown("""
            <div style="text-align: center; padding: 2rem;">
                <div style="
                    display: inline-block;
                    width: 50px; height: 50px;
                    border: 3px solid rgba(255,255,255,0.06);
                    border-top: 3px solid #6c63ff;
                    border-right: 3px solid #00d4aa;
                    border-radius: 50%;
                    animation: spin 0.7s linear infinite;
                "></div>
                <p style="
                    font-family: 'Inter', sans-serif;
                    color: #9d9db8;
                    font-size: 0.9rem;
                    margin-top: 1rem;
                    animation: fadeInUp 0.5s ease;
                ">🧠 AI is analyzing the X-ray...</p>
            </div>
            <style>
            @keyframes spin { to { transform: rotate(360deg); } }
            </style>
            """, unsafe_allow_html=True)

            image = Image.open(file).convert("RGB")

            # Run full pipeline
            results = full_prediction_pipeline(model, gradcam, image)

            # Store results
            st.session_state.update({
                "name": name,
                "age": age,
                "gender": gender,
                "symptoms": symptoms,
                "image": image,
                "display_image": results["display_image"],
                "pred_class": results["pred_class"],
                "confidence": results["confidence"],
                "gradcam_overlay": results["gradcam_overlay"],
                "heatmap_colored": results["heatmap_colored"],
                "comparison": results["comparison"],
                "all_predictions": results["all_predictions"],
            })

            # Update analytics
            st.session_state.total_scans += 1
            st.session_state.disease_counts[results["pred_class"]] += 1
            st.session_state.scan_history.append({
                "name": name,
                "disease": results["pred_class"],
                "confidence": results["confidence"],
                "time": datetime.now().strftime("%d-%b-%Y %I:%M %p"),
            })

            loading_placeholder.empty()
            st.toast(f"✅ Analysis complete! Detected: {results['pred_class']}", icon="🫁")

    elif submitted and not file:
        st.warning("⚠️ Please upload a chest X-ray image before analyzing.")


# ── TAB 2: RESULTS ──
with tab_results:
    if st.session_state.pred_class is not None:

        # Prediction result banner
        render_prediction_result(st.session_state.pred_class, st.session_state.confidence)

        st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

        # Full Grad-CAM Comparison (Original | Heatmap | Overlay)
        if st.session_state.comparison is not None:
            st.markdown("""
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.75rem;
                color: #6b6b8a;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-weight: 600;
                margin-bottom: 0.4rem;
            ">🔍 Enhanced Grad-CAM Analysis (Original | Heatmap | Overlay)</div>
            """, unsafe_allow_html=True)
            st.image(st.session_state.comparison, use_container_width=True)
            st.markdown("""
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.75rem;
                color: #6b6b8a;
                margin-top: 0.5rem;
            ">
            ✨ Production-grade visualization: Detects pathological regions while ignoring borders, labels, and black background.
            Disease-specific patterns:<br>
            • <b>Normal:</b> Little to no activation in lung fields<br>
            • <b>COVID-19:</b> Bilateral peripheral lower lobe consolidation<br>
            • <b>Pneumonia:</b> Patchy consolidation zones (airspace disease)<br>
            • <b>Pneumothorax:</b> Pleural edge and peripheral regions<br>
            • <b>Tuberculosis:</b> Upper lobe/apical suspicious areas
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

        # Original image display
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("""
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.75rem;
                color: #6b6b8a;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-weight: 600;
                margin-bottom: 0.4rem;
            ">Original Chest X-ray</div>
            """, unsafe_allow_html=True)
            st.image(st.session_state.display_image, use_container_width=True)

        with col_img2:
            st.markdown("""
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.75rem;
                color: #6b6b8a;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-weight: 600;
                margin-bottom: 0.4rem;
            ">Grad-CAM Heatmap (Lung-Masked)</div>
            """, unsafe_allow_html=True)
            st.image(st.session_state.gradcam_overlay, use_container_width=True)

        st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

        # Confidence bars + Disease info side by side
        col_conf, col_info = st.columns([1, 1])
        with col_conf:
            render_confidence_bars(st.session_state.all_predictions)
        with col_info:
            render_disease_info(st.session_state.pred_class)

        st.markdown("<div style='height: 1.5rem'></div>", unsafe_allow_html=True)

        # Download buttons
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            # PDF Report
            pdf_bytes = generate_professional_report(
                name=st.session_state.name,
                age=st.session_state.age,
                gender=st.session_state.gender,
                symptoms=st.session_state.symptoms,
                disease=st.session_state.pred_class,
                confidence=st.session_state.confidence,
                predictions=st.session_state.all_predictions,
                original_image=st.session_state.image,
                gradcam_overlay=st.session_state.gradcam_overlay,
            )
            st.download_button(
                "📄 Download Professional Report (PDF)",
                data=pdf_bytes,
                file_name=f"LungAI_Report_{st.session_state.name or 'Patient'}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with col_dl2:
            # Download heatmap
            import cv2
            import tempfile
            heatmap_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            overlay_bgr = cv2.cvtColor(st.session_state.gradcam_overlay, cv2.COLOR_RGB2BGR)
            cv2.imwrite(heatmap_file.name, overlay_bgr)
            with open(heatmap_file.name, "rb") as f:
                st.download_button(
                    "🔥 Download Heatmap Image",
                    data=f.read(),
                    file_name=f"GradCAM_Heatmap_{st.session_state.pred_class}.png",
                    mime="image/png",
                    use_container_width=True,
                )

    else:
        # Empty state
        st.markdown("""
        <div style="
            text-align: center;
            padding: 4rem 2rem;
        ">
            <div style="font-size: 4rem; margin-bottom: 1rem; opacity: 0.3;">🫁</div>
            <div style="
                font-family: 'Outfit', sans-serif;
                font-size: 1.3rem;
                font-weight: 600;
                color: #6b6b8a;
                margin-bottom: 0.5rem;
            ">No Results Yet</div>
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.85rem;
                color: #4a4a6a;
            ">Upload a chest X-ray in the Analyze tab to get started.</div>
        </div>
        """, unsafe_allow_html=True)


# ── TAB 3: ABOUT ──
with tab_about:
    st.markdown("""
    <div style="
        font-family: 'Outfit', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: #e8e8f0;
        margin-bottom: 1rem;
    ">About This System</div>
    """, unsafe_allow_html=True)

    glass_card("""
    <div style="font-family: 'Inter', sans-serif; color: #b8b8d0; font-size: 0.9rem; line-height: 1.8;">
        <h3 style="color: #e8e8f0; font-family: 'Outfit', sans-serif; margin-bottom: 0.8rem;">
            🧠 AI-Powered Lung Disease Diagnosis
        </h3>
        <p>This system uses a <strong>ResNet-101 deep learning model</strong> trained on thousands of
        chest X-ray images to classify lung conditions into 5 categories:</p>
        <ul>
            <li>🦠 <strong>COVID-19</strong> — Viral pneumonia</li>
            <li>✅ <strong>Normal</strong> — Healthy lungs</li>
            <li>🔥 <strong>Pneumonia</strong> — Bacterial/viral infection</li>
            <li>💨 <strong>Pneumothorax</strong> — Collapsed lung</li>
            <li>🫁 <strong>Tuberculosis</strong> — Chronic TB infection</li>
        </ul>
        <h4 style="color: #e8e8f0; margin-top: 1rem;">Key Technologies</h4>
        <ul>
            <li><strong>CLAHE Preprocessing</strong> — Enhanced X-ray contrast</li>
            <li><strong>Lung Segmentation</strong> — OpenCV-based lung field isolation</li>
            <li><strong>Grad-CAM</strong> — Explainable AI heatmaps (lung-masked)</li>
            <li><strong>Transfer Learning</strong> — ResNet-101 from ImageNet</li>
        </ul>
        <div style="
            margin-top: 1rem;
            padding: 0.8rem;
            background: rgba(108, 99, 255, 0.06);
            border-left: 3px solid #6c63ff;
            border-radius: 0 10px 10px 0;
            font-size: 0.82rem;
            color: #9d9db8;
        ">
            ⚕️ <strong>Disclaimer:</strong> This system is designed for educational and screening purposes only.
            All results should be validated by qualified medical professionals.
        </div>
    </div>
    """)

    # Scan history
    if st.session_state.scan_history:
        st.markdown("""
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 1.1rem;
            font-weight: 600;
            color: #e8e8f0;
            margin: 1.5rem 0 0.8rem;
        ">📜 Recent Scan History</div>
        """, unsafe_allow_html=True)

        for entry in reversed(st.session_state.scan_history[-10:]):
            disease_colors = {
                "COVID": "#ff6b6b", "Normal": "#00d4aa",
                "Pneumonia": "#ffa726", "Pneumothorax": "#e040fb",
                "Tuberculosis": "#ff5252",
            }
            color = disease_colors.get(entry["disease"], "#6c63ff")
            st.markdown(f"""
            <div style="
                background: rgba(255,255,255,0.03);
                border: 1px solid rgba(255,255,255,0.06);
                border-left: 3px solid {color};
                border-radius: 10px;
                padding: 0.7rem 1rem;
                margin-bottom: 0.5rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-family: 'Inter', sans-serif;
            ">
                <div>
                    <span style="color: #e8e8f0; font-weight: 500; font-size: 0.85rem;">{entry['name'] or 'Patient'}</span>
                    <span style="
                        background: {color}18;
                        color: {color};
                        padding: 0.15rem 0.5rem;
                        border-radius: 50px;
                        font-size: 0.7rem;
                        font-weight: 600;
                        margin-left: 0.5rem;
                    ">{entry['disease']}</span>
                </div>
                <div style="color: #6b6b8a; font-size: 0.72rem;">{entry['time']}</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════
render_footer()
