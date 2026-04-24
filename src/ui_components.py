# ============================================================
#  UI COMPONENTS — Futuristic Glassmorphism Theme
#  Google Gemini + Apple-inspired design system
# ============================================================

import streamlit as st
import streamlit.components.v1 as components
import base64
from pathlib import Path


# ─────────────────────────────────────────────
#  INJECT FULL PREMIUM CSS + ANIMATED BACKGROUND
# ─────────────────────────────────────────────
def inject_premium_css():
    """Inject the complete futuristic CSS theme into the Streamlit page."""
    st.markdown("""
    <style>
    /* ═══════ GOOGLE FONTS ═══════ */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ═══════ ROOT VARIABLES ═══════ */
    :root {
        --bg-primary: #0a0a1a;
        --bg-secondary: #12122a;
        --glass-bg: rgba(255, 255, 255, 0.04);
        --glass-border: rgba(255, 255, 255, 0.08);
        --glass-hover: rgba(255, 255, 255, 0.08);
        --text-primary: #e8e8f0;
        --text-secondary: #9d9db8;
        --text-muted: #6b6b8a;
        --accent-primary: #6c63ff;
        --accent-secondary: #00d4aa;
        --accent-gradient: linear-gradient(135deg, #6c63ff 0%, #00d4aa 50%, #ff6b9d 100%);
        --accent-gradient-2: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --danger: #ff4757;
        --warning: #ffa726;
        --success: #00d4aa;
        --radius-sm: 8px;
        --radius-md: 14px;
        --radius-lg: 20px;
        --radius-xl: 28px;
        --shadow-glass: 0 8px 32px rgba(0, 0, 0, 0.3);
        --shadow-glow: 0 0 30px rgba(108, 99, 255, 0.15);
        --font-primary: 'Outfit', sans-serif;
        --font-secondary: 'Inter', sans-serif;
    }

    /* ═══════ BASE RESET ═══════ */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: var(--bg-primary) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-primary) !important;
    }

    /* ═══════ ANIMATED GRADIENT BLOBS BACKGROUND ═══════ */
    [data-testid="stApp"]::before {
        content: '';
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        z-index: -1;
        background:
            radial-gradient(ellipse 600px 600px at 15% 20%, rgba(108, 99, 255, 0.12) 0%, transparent 70%),
            radial-gradient(ellipse 500px 500px at 85% 30%, rgba(0, 212, 170, 0.10) 0%, transparent 70%),
            radial-gradient(ellipse 450px 450px at 50% 80%, rgba(255, 107, 157, 0.08) 0%, transparent 70%),
            radial-gradient(ellipse 350px 350px at 30% 60%, rgba(102, 126, 234, 0.07) 0%, transparent 70%);
        animation: blobDrift 18s ease-in-out infinite alternate;
    }

    @keyframes blobDrift {
        0%   { transform: translate(0, 0) scale(1); }
        25%  { transform: translate(30px, -20px) scale(1.05); }
        50%  { transform: translate(-20px, 30px) scale(0.97); }
        75%  { transform: translate(15px, 15px) scale(1.03); }
        100% { transform: translate(-10px, -25px) scale(1); }
    }

    /* ═══════ HIDE STREAMLIT CHROME ═══════ */
    #MainMenu, header[data-testid="stHeader"], footer,
    .stDeployButton, [data-testid="stToolbar"] {
        display: none !important;
    }

    /* ═══════ SCROLLBAR ═══════ */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, var(--accent-primary), var(--accent-secondary));
        border-radius: 10px;
    }

    /* ═══════ SIDEBAR — GLASS PANEL ═══════ */
    section[data-testid="stSidebar"] {
        background: rgba(10, 10, 30, 0.85) !important;
        backdrop-filter: blur(20px) saturate(1.4) !important;
        -webkit-backdrop-filter: blur(20px) saturate(1.4) !important;
        border-right: 1px solid var(--glass-border) !important;
    }
    section[data-testid="stSidebar"] * {
        color: var(--text-primary) !important;
    }

    /* ═══════ MAIN CONTAINER ═══════ */
    .main .block-container {
        max-width: 1200px !important;
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }

    /* ═══════ GLASS CARDS ═══════ */
    [data-testid="stForm"],
    [data-testid="stExpander"],
    .stAlert {
        background: var(--glass-bg) !important;
        backdrop-filter: blur(16px) saturate(1.3) !important;
        -webkit-backdrop-filter: blur(16px) saturate(1.3) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-lg) !important;
        box-shadow: var(--shadow-glass) !important;
        padding: 1.2rem !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    [data-testid="stForm"]:hover,
    [data-testid="stExpander"]:hover {
        border-color: rgba(108, 99, 255, 0.25) !important;
        box-shadow: var(--shadow-glass), var(--shadow-glow) !important;
    }

    /* ═══════ TEXT INPUTS ═══════ */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div,
    .stTextArea textarea {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-secondary) !important;
        font-size: 0.95rem !important;
        padding: 0.6rem 1rem !important;
        transition: all 0.3s ease !important;
    }
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus,
    .stTextArea textarea:focus {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 3px rgba(108, 99, 255, 0.15) !important;
    }

    /* ═══════ LABELS ═══════ */
    .stTextInput label, .stNumberInput label,
    .stSelectbox label, .stFileUploader label,
    .stTextArea label {
        color: var(--text-secondary) !important;
        font-family: var(--font-primary) !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.02em !important;
    }

    /* ═══════ BUTTONS ═══════ */
    .stButton > button {
        background: var(--accent-gradient) !important;
        color: #fff !important;
        border: none !important;
        border-radius: var(--radius-md) !important;
        padding: 0.65rem 2rem !important;
        font-family: var(--font-primary) !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        letter-spacing: 0.03em !important;
        cursor: pointer !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 15px rgba(108, 99, 255, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 8px 25px rgba(108, 99, 255, 0.45) !important;
    }
    .stButton > button:active {
        transform: translateY(0) scale(0.98) !important;
    }

    /* ═══════ DOWNLOAD BUTTON ═══════ */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #00d4aa 0%, #00b894 100%) !important;
        color: #fff !important;
        border: none !important;
        border-radius: var(--radius-md) !important;
        padding: 0.65rem 2rem !important;
        font-family: var(--font-primary) !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 15px rgba(0, 212, 170, 0.3) !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    .stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 8px 25px rgba(0, 212, 170, 0.45) !important;
    }

    /* ═══════ FILE UPLOADER ═══════ */
    [data-testid="stFileUploader"] {
        background: var(--glass-bg) !important;
        border: 2px dashed rgba(108, 99, 255, 0.3) !important;
        border-radius: var(--radius-lg) !important;
        padding: 1rem !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent-primary) !important;
        background: rgba(108, 99, 255, 0.05) !important;
    }

    /* ═══════ IMAGES ═══════ */
    [data-testid="stImage"] {
        border-radius: var(--radius-lg) !important;
        overflow: hidden !important;
        border: 1px solid var(--glass-border) !important;
        box-shadow: var(--shadow-glass) !important;
        transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    [data-testid="stImage"]:hover {
        transform: scale(1.02) !important;
    }
    [data-testid="stImage"] img {
        border-radius: var(--radius-lg) !important;
    }

    /* ═══════ TABS ═══════ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: var(--glass-bg) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-secondary) !important;
        font-family: var(--font-primary) !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent-gradient) !important;
        color: #fff !important;
        border-color: transparent !important;
    }

    /* ═══════ METRIC CARDS ═══════ */
    [data-testid="stMetric"] {
        background: var(--glass-bg) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-lg) !important;
        padding: 1.2rem !important;
        box-shadow: var(--shadow-glass) !important;
        transition: all 0.35s ease !important;
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(108, 99, 255, 0.3) !important;
        transform: translateY(-3px) !important;
    }
    [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-family: var(--font-primary) !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-family: var(--font-secondary) !important;
    }

    /* ═══════ PROGRESS / BARS ═══════ */
    .stProgress > div > div > div {
        background: var(--accent-gradient) !important;
        border-radius: 10px !important;
    }

    /* ═══════ SUCCESS / INFO / WARNING ALERTS ═══════ */
    .stAlert [data-testid="stNotificationContentSuccess"] {
        background: rgba(0, 212, 170, 0.08) !important;
        border-left: 4px solid var(--success) !important;
        color: var(--text-primary) !important;
    }
    .stAlert [data-testid="stNotificationContentInfo"] {
        background: rgba(108, 99, 255, 0.08) !important;
        border-left: 4px solid var(--accent-primary) !important;
        color: var(--text-primary) !important;
    }
    .stAlert [data-testid="stNotificationContentWarning"] {
        background: rgba(255, 167, 38, 0.08) !important;
        border-left: 4px solid var(--warning) !important;
        color: var(--text-primary) !important;
    }
    .stAlert [data-testid="stNotificationContentError"] {
        background: rgba(255, 71, 87, 0.08) !important;
        border-left: 4px solid var(--danger) !important;
        color: var(--text-primary) !important;
    }

    /* ═══════ CHAT INPUT ═══════ */
    [data-testid="stChatInput"] textarea {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-secondary) !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: var(--accent-primary) !important;
    }

    /* ═══════ CHAT MESSAGE BUBBLES ═══════ */
    [data-testid="stChatMessage"] {
        background: var(--glass-bg) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-lg) !important;
        padding: 0.8rem 1rem !important;
        margin-bottom: 0.5rem !important;
    }

    /* ═══════ DIVIDER ═══════ */
    hr {
        border-color: var(--glass-border) !important;
        opacity: 0.5 !important;
    }

    /* ═══════ MARKDOWN ═══════ */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: var(--text-primary) !important;
        font-family: var(--font-primary) !important;
    }
    .stMarkdown p, .stMarkdown li {
        color: var(--text-secondary) !important;
        font-family: var(--font-secondary) !important;
        line-height: 1.7 !important;
    }
    .stMarkdown a {
        color: var(--accent-primary) !important;
    }

    /* ═══════ COLUMNS SPACING ═══════ */
    [data-testid="column"] {
        padding: 0.3rem !important;
    }

    /* ═══════ SELECTBOX DROPDOWN ═══════ */
    [data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
    }
    [data-baseweb="popover"] {
        background: var(--bg-secondary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
    }
    [data-baseweb="menu"] {
        background: var(--bg-secondary) !important;
    }
    [role="option"] {
        color: var(--text-primary) !important;
    }
    [role="option"]:hover {
        background: rgba(108, 99, 255, 0.15) !important;
    }

    /* ═══════ TOAST NOTIFICATIONS ═══════ */
    [data-testid="stToast"] {
        background: var(--bg-secondary) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
    }

    /* ═══════ FADE-IN ANIMATION ═══════ */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .main .block-container > div {
        animation: fadeInUp 0.6s ease-out;
    }

    /* ═══════ PULSE ANIMATION FOR LOGO ═══════ */
    @keyframes gentlePulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.03); }
    }

    /* ═══════ NUMBER INPUT ARROWS ═══════ */
    .stNumberInput button {
        background: rgba(108, 99, 255, 0.15) !important;
        border: 1px solid var(--glass-border) !important;
        color: var(--text-primary) !important;
    }

    /* ═══════ SPINNER ═══════ */
    .stSpinner > div {
        border-top-color: var(--accent-primary) !important;
    }

    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HERO HEADER — animated gradient text
# ─────────────────────────────────────────────
def render_hero_header():
    """Render a stunning animated hero header at the top of the page."""
    st.markdown("""
    <div style="
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        margin-bottom: 1rem;
    ">
        <div style="
            font-size: 3rem;
            margin-bottom: 0.3rem;
            animation: gentlePulse 3s ease-in-out infinite;
            display: inline-block;
        ">🫁</div>
        <h1 style="
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            font-size: 2.4rem;
            background: linear-gradient(135deg, #6c63ff 0%, #00d4aa 40%, #ff6b9d 70%, #6c63ff 100%);
            background-size: 200% auto;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            animation: gradientShift 4s ease infinite;
            margin: 0;
            padding: 0;
            line-height: 1.2;
        ">Lung Disease AI</h1>
        <p style="
            font-family: 'Inter', sans-serif;
            color: #9d9db8;
            font-size: 1rem;
            font-weight: 400;
            margin-top: 0.5rem;
            letter-spacing: 0.04em;
        ">Deep Learning Powered Chest X-Ray Diagnosis with Explainable Grad-CAM</p>
    </div>
    <style>
    @keyframes gradientShift {
        0%   { background-position: 0% center; }
        50%  { background-position: 200% center; }
        100% { background-position: 0% center; }
    }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  GLASS CARD WRAPPER
# ─────────────────────────────────────────────
def glass_card(content_html: str, accent_color: str = "rgba(108, 99, 255, 0.15)"):
    """Wrap arbitrary HTML in a glassmorphism card."""
    st.markdown(f"""
    <div style="
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px) saturate(1.3);
        -webkit-backdrop-filter: blur(16px) saturate(1.3);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25), inset 0 0 0 1px {accent_color};
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
    ">
        {content_html}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  METRIC CARD — for dashboard stats
# ─────────────────────────────────────────────
def metric_card(icon: str, label: str, value: str, color: str = "#6c63ff"):
    """Render a premium metric card with icon and value."""
    st.markdown(f"""
    <div style="
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 16px;
        padding: 1.3rem 1.2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: all 0.35s ease;
        cursor: default;
    " onmouseover="this.style.transform='translateY(-4px)';this.style.boxShadow='0 8px 30px rgba(0,0,0,0.3), 0 0 20px {color}22';"
      onmouseout="this.style.transform='translateY(0)';this.style.boxShadow='0 4px 20px rgba(0,0,0,0.2)';">
        <div style="font-size: 1.8rem; margin-bottom: 0.3rem;">{icon}</div>
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 1.6rem;
            font-weight: 700;
            color: {color};
            line-height: 1.2;
        ">{value}</div>
        <div style="
            font-family: 'Inter', sans-serif;
            font-size: 0.78rem;
            color: #9d9db8;
            margin-top: 0.3rem;
            letter-spacing: 0.03em;
        ">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  PREDICTION RESULT CARD
# ─────────────────────────────────────────────
def render_prediction_result(disease: str, confidence: float):
    """Render a large, colorful prediction result banner."""
    # Color mapping for diseases
    disease_colors = {
        "COVID": "#ff6b6b",
        "Normal": "#00d4aa",
        "Pneumonia": "#ffa726",
        "Pneumothorax": "#e040fb",
        "Tuberculosis": "#ff5252",
    }
    color = disease_colors.get(disease, "#6c63ff")
    status = "Healthy" if disease == "Normal" else "Condition Detected"
    badge_bg = "rgba(0, 212, 170, 0.15)" if disease == "Normal" else "rgba(255, 71, 87, 0.15)"
    badge_border = "#00d4aa" if disease == "Normal" else "#ff4757"

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 4px solid {color};
        border-radius: 20px;
        padding: 1.8rem 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25), 0 0 40px {color}11;
    ">
        <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.8rem;">
            <span style="
                background: {badge_bg};
                border: 1px solid {badge_border};
                color: {badge_border};
                padding: 0.3rem 0.9rem;
                border-radius: 50px;
                font-size: 0.75rem;
                font-family: 'Inter', sans-serif;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
            ">{status}</span>
        </div>
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: {color};
            margin-bottom: 0.3rem;
        ">{disease}</div>
        <div style="
            font-family: 'Inter', sans-serif;
            font-size: 0.9rem;
            color: #9d9db8;
        ">Model Confidence: <span style="color: {color}; font-weight: 600;">{confidence:.1f}%</span></div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  CONFIDENCE BAR — horizontal gradient bar
# ─────────────────────────────────────────────
def render_confidence_bars(predictions: list):
    """Render a list of gradient confidence bars for all classes."""
    colors = {
        "COVID": "#ff6b6b",
        "Normal": "#00d4aa",
        "Pneumonia": "#ffa726",
        "Pneumothorax": "#e040fb",
        "Tuberculosis": "#ff5252",
    }
    bars_html = ""
    for label, prob in predictions:
        pct = prob * 100
        color = colors.get(label, "#6c63ff")
        bars_html += f"""
        <div style="margin-bottom: 0.7rem;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                <span style="font-family: 'Inter', sans-serif; font-size: 0.82rem; color: #e8e8f0; font-weight: 500;">{label}</span>
                <span style="font-family: 'Outfit', sans-serif; font-size: 0.82rem; color: {color}; font-weight: 600;">{pct:.1f}%</span>
            </div>
            <div style="
                background: rgba(255,255,255,0.05);
                border-radius: 8px;
                height: 8px;
                overflow: hidden;
            ">
                <div style="
                    width: {pct}%;
                    height: 100%;
                    background: linear-gradient(90deg, {color}, {color}88);
                    border-radius: 8px;
                    transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
                "></div>
            </div>
        </div>
        """

    html = f"""
    <div style="
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 18px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.2);
        width: 100%;
        box-sizing: border-box;
    ">
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 1rem;
            font-weight: 600;
            color: #e8e8f0;
            margin-bottom: 1rem;
        ">📊 Model Confidence Breakdown</div>
        {bars_html}
    </div>
    """
    height = 120 + len(predictions) * 50
    components.html(html, height=height, scrolling=False)


# ─────────────────────────────────────────────
#  LOADING SPINNER
# ─────────────────────────────────────────────
def render_loading_animation():
    """Show a premium loading animation."""
    st.markdown("""
    <div style="text-align: center; padding: 2rem;">
        <div style="
            display: inline-block;
            width: 48px; height: 48px;
            border: 3px solid rgba(255,255,255,0.08);
            border-top: 3px solid #6c63ff;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        "></div>
        <p style="
            font-family: 'Inter', sans-serif;
            color: #9d9db8;
            font-size: 0.85rem;
            margin-top: 1rem;
        ">Analyzing X-ray with AI...</p>
    </div>
    <style>
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR HEADER
# ─────────────────────────────────────────────
def render_sidebar_header():
    """Render a branded sidebar header."""
    st.markdown("""
    <div style="
        text-align: center;
        padding: 1rem 0.5rem 0.8rem;
        border-bottom: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 1rem;
    ">
        <div style="font-size: 2rem; margin-bottom: 0.3rem;">🤖</div>
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 1.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6c63ff, #00d4aa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        ">AI Medical Assistant</div>
        <div style="
            font-family: 'Inter', sans-serif;
            font-size: 0.72rem;
            color: #6b6b8a;
            margin-top: 0.2rem;
        ">Powered by Deep Learning</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  QUICK QUESTION CHIPS
# ─────────────────────────────────────────────
def render_suggested_questions():
    """Return a list of suggested medical questions for the chatbot."""
    return [
        "What is Pneumonia?",
        "COVID vs Pneumonia symptoms?",
        "What does a normal X-ray look like?",
        "How does Grad-CAM work?",
        "What is Pneumothorax?",
        "TB symptoms and signs?",
    ]


# ─────────────────────────────────────────────
#  DISEASE INFO CARD
# ─────────────────────────────────────────────
def render_disease_info(disease: str):
    """Render detailed disease information based on prediction."""
    info_map = {
        "COVID": {
            "icon": "🦠",
            "desc": "COVID-19 pneumonia typically shows bilateral ground-glass opacities, often peripheral and lower-lobe predominant. In advanced cases, consolidation may be observed.",
            "action": "Immediate RT-PCR testing recommended. Isolate the patient and monitor oxygen saturation. Consider HRCT for detailed assessment.",
            "severity": "High",
        },
        "Normal": {
            "icon": "✅",
            "desc": "The chest X-ray appears normal with clear lung fields, no consolidation, no pleural effusion, and normal cardiac silhouette.",
            "action": "No immediate intervention required. Continue routine health monitoring and maintain a healthy lifestyle.",
            "severity": "None",
        },
        "Pneumonia": {
            "icon": "🔥",
            "desc": "Pneumonia presents as areas of consolidation (white patches) in one or both lungs. Can be bacterial, viral, or fungal in origin.",
            "action": "Start empirical antibiotic therapy. Obtain sputum culture. Monitor respiratory rate and oxygen levels closely.",
            "severity": "Moderate-High",
        },
        "Pneumothorax": {
            "icon": "💨",
            "desc": "Pneumothorax is identified by a visible pleural line with absence of lung markings beyond it. Air trapped in the pleural space causes lung collapse.",
            "action": "Urgent chest tube insertion for large pneumothorax. Small ones may be observed. Avoid positive pressure ventilation.",
            "severity": "High",
        },
        "Tuberculosis": {
            "icon": "🫁",
            "desc": "Tuberculosis (TB) often shows upper-lobe cavitary lesions, nodular infiltrates, hilar lymphadenopathy, and pleural effusions.",
            "action": "Initiate DOTS therapy (Directly Observed Treatment). Sputum AFB smear and culture recommended. Contact tracing is essential.",
            "severity": "High",
        },
    }
    data = info_map.get(disease, info_map["Normal"])
    sev_color = "#00d4aa" if data["severity"] == "None" else "#ffa726" if "Moderate" in data["severity"] else "#ff4757"

    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.03);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 18px;
        padding: 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.2);
    ">
        <div style="
            font-family: 'Outfit', sans-serif;
            font-size: 1.1rem;
            font-weight: 600;
            color: #e8e8f0;
            margin-bottom: 0.8rem;
        ">{data['icon']} Clinical Insight — {disease}</div>
        <div style="
            display: inline-block;
            background: {sev_color}18;
            border: 1px solid {sev_color};
            color: {sev_color};
            padding: 0.2rem 0.7rem;
            border-radius: 50px;
            font-size: 0.7rem;
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            letter-spacing: 0.05em;
            margin-bottom: 0.8rem;
        ">SEVERITY: {data['severity']}</div>
        <p style="
            font-family: 'Inter', sans-serif;
            font-size: 0.88rem;
            color: #b8b8d0;
            line-height: 1.7;
            margin-bottom: 0.8rem;
        ">{data['desc']}</p>
        <div style="
            background: rgba(108, 99, 255, 0.06);
            border-left: 3px solid #6c63ff;
            border-radius: 0 10px 10px 0;
            padding: 0.8rem 1rem;
        ">
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.78rem;
                font-weight: 600;
                color: #6c63ff;
                margin-bottom: 0.3rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            ">Recommended Action</div>
            <div style="
                font-family: 'Inter', sans-serif;
                font-size: 0.85rem;
                color: #b8b8d0;
                line-height: 1.6;
            ">{data['action']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
def render_footer():
    """Render a branded footer."""
    st.markdown("""
    <div style="
        text-align: center;
        padding: 2rem 1rem 1rem;
        margin-top: 2rem;
        border-top: 1px solid rgba(255,255,255,0.05);
    ">
        <p style="
            font-family: 'Inter', sans-serif;
            font-size: 0.72rem;
            color: #6b6b8a;
            line-height: 1.8;
        ">
            ⚕️ This AI system is for educational and research purposes only.<br>
            Always consult qualified medical professionals for clinical decisions.<br>
            <span style="color: #4a4a6a;">Powered by ResNet · Grad-CAM · Deep Learning</span>
        </p>
    </div>
    """, unsafe_allow_html=True)
