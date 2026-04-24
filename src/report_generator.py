# ============================================================
#  PROFESSIONAL PDF REPORT GENERATOR
#  Hospital-grade, branded, detailed medical report.
# ============================================================

import numpy as np
import cv2
import tempfile
from datetime import datetime
from fpdf import FPDF


# ─────────────────────────────────────────────
#  COLOR PALETTE
# ─────────────────────────────────────────────
NAVY = (15, 23, 42)
BLUE = (59, 130, 246)
DARK_BLUE = (30, 58, 138)
LIGHT_BLUE = (219, 234, 254)
GREEN = (16, 185, 129)
RED = (239, 68, 68)
ORANGE = (245, 158, 11)
GRAY = (107, 114, 128)
LIGHT_GRAY = (243, 244, 246)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# ─────────────────────────────────────────────
#  DISEASE DESCRIPTIONS FOR REPORT
# ─────────────────────────────────────────────
DISEASE_DETAILS = {
    "COVID": {
        "desc": "COVID-19 pneumonia caused by SARS-CoV-2, presenting with bilateral ground-glass opacities on chest X-ray, predominantly in peripheral and lower lobe distribution.",
        "findings": "Bilateral ground-glass opacities (GGOs) noted, with peripheral and basal predominance. No significant pleural effusion. Possible air bronchograms may be present in advanced cases.",
        "recommendation": "1. RT-PCR confirmatory testing recommended.\n2. Monitor oxygen saturation continuously.\n3. Consider HRCT thorax for detailed assessment.\n4. Isolate patient as per infection control guidelines.\n5. Follow institutional COVID-19 treatment protocol."
    },
    "Normal": {
        "desc": "Chest radiograph shows normal cardiopulmonary structures. Both lung fields are clear with no evidence of consolidation, pleural effusion, or pneumothorax.",
        "findings": "Both lung fields are clear and well-expanded. Cardiac silhouette is within normal limits (CTR < 0.5). Costophrenic angles are sharp bilaterally. Mediastinal structures appear normal. No bony abnormalities.",
        "recommendation": "1. No immediate medical intervention required.\n2. Continue routine health monitoring.\n3. Maintain healthy lifestyle and regular exercise.\n4. Follow up as clinically indicated."
    },
    "Pneumonia": {
        "desc": "Pneumonia identified - infectious inflammatory condition of the lung parenchyma, characterized by consolidation on chest radiograph.",
        "findings": "Areas of consolidation noted in the lung field(s), with possible air bronchograms. May be accompanied by parapneumonic effusion. Cardiac silhouette assessment recommended.",
        "recommendation": "1. Start empirical antibiotic therapy after sputum culture.\n2. Complete blood count and inflammatory markers (CRP, ESR).\n3. Oxygen supplementation if SpO2 < 94%.\n4. Chest physiotherapy and adequate hydration.\n5. Follow-up X-ray in 6 weeks to confirm resolution."
    },
    "Pneumothorax": {
        "desc": "Pneumothorax detected - accumulation of air in the pleural space leading to partial or complete lung collapse.",
        "findings": "Visible pleural line identified with absence of lung markings beyond it, indicating pneumothorax. Assessment of size percentage and mediastinal shift is recommended.",
        "recommendation": "1. URGENT: Assess for tension pneumothorax signs.\n2. Small (<20%): Observation with serial X-rays.\n3. Large/symptomatic: Chest tube insertion (tube thoracostomy).\n4. Surgical consultation for recurrent pneumothorax.\n5. Avoid positive pressure ventilation if possible."
    },
    "Tuberculosis": {
        "desc": "Findings suggestive of Pulmonary Tuberculosis - chronic mycobacterial infection typically affecting upper lobes with cavitary and fibrotic changes.",
        "findings": "Upper lobe opacity with possible cavitary changes. Fibronodular pattern may be present. Look for hilar lymphadenopathy and pleural involvement. Miliary pattern to be ruled out.",
        "recommendation": "1. Sputum AFB smear and culture (3 samples).\n2. GeneXpert MTB/RIF for rapid diagnosis.\n3. Initiate DOTS therapy upon confirmation.\n4. Contact tracing and screening of close contacts.\n5. Drug susceptibility testing for treatment guidance.\n6. Notify public health authorities."
    }
}


# ─────────────────────────────────────────────
#  MAIN PDF GENERATOR
# ─────────────────────────────────────────────
def generate_professional_report(
    name: str,
    age: int,
    gender: str,
    symptoms: str,
    disease: str,
    confidence: float,
    predictions: list,
    original_image,
    gradcam_overlay,
    hospital_name: str = "AI MEDICAL DIAGNOSTICS CENTER",
    hospital_address: str = "Healthcare Innovation Hub, New Delhi, India",
    hospital_phone: str = "+91-11-2345-6789",
) -> bytes:
    """Generate a hospital-grade professional PDF report.

    Returns:
        PDF bytes ready for download.
    """

    report_date = datetime.now().strftime("%d %B %Y")
    report_time = datetime.now().strftime("%I:%M %p")
    report_id = f"XR-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    # Severity assessment
    if disease == "Normal":
        severity = "None - Normal Study"
        severity_color = GREEN
        urgency = "Routine"
    elif confidence > 85:
        severity = "High Confidence Finding"
        severity_color = RED
        urgency = "Urgent"
    elif confidence > 60:
        severity = "Moderate Confidence Finding"
        severity_color = ORANGE
        urgency = "Semi-Urgent"
    else:
        severity = "Low Confidence - Correlation Advised"
        severity_color = ORANGE
        urgency = "Routine"

    details = DISEASE_DETAILS.get(disease, DISEASE_DETAILS["Normal"])

    # ── Create PDF ──
    pdf = FPDF(orientation='P', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pw = pdf.w - 20  # printable width (10mm margin each side)

    # ═══════ HEADER BAR ═══════
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, 210, 38, 'F')

    # Hospital name in header
    pdf.set_font("Arial", "B", 18)
    pdf.set_text_color(*WHITE)
    pdf.set_xy(10, 8)
    pdf.cell(pw, 8, hospital_name, align="C")

    # Sub-header
    pdf.set_font("Arial", "", 9)
    pdf.set_xy(10, 18)
    pdf.cell(pw, 5, f"{hospital_address}  |  {hospital_phone}", align="C")

    # Report type badge
    pdf.set_font("Arial", "B", 8)
    pdf.set_fill_color(*BLUE)
    badge_text = "AI-POWERED RADIOLOGICAL ANALYSIS REPORT"
    badge_w = pdf.get_string_width(badge_text) + 12
    pdf.set_xy((210 - badge_w) / 2, 27)
    pdf.cell(badge_w, 7, badge_text, fill=True, align="C")

    pdf.ln(18)
    pdf.set_text_color(*BLACK)

    # ═══════ PATIENT INFORMATION TABLE ═══════
    _section_header(pdf, pw, "PATIENT INFORMATION")

    pdf.set_font("Arial", "", 9)
    pdf.set_fill_color(*LIGHT_GRAY)

    # Row 1
    _info_cell(pdf, "Patient Name", name or "Not Provided", pw/2, True)
    _info_cell(pdf, "Report ID", report_id, pw/2, True, ln=True)

    # Row 2
    _info_cell(pdf, "Age / Gender", f"{age} years / {gender}", pw/2, False)
    _info_cell(pdf, "Date", f"{report_date}  {report_time}", pw/2, False, ln=True)

    # Row 3
    _info_cell(pdf, "Chief Complaints", symptoms or "Not Specified", pw, True, ln=True)

    pdf.ln(4)

    # ═══════ AI DIAGNOSIS RESULT ═══════
    _section_header(pdf, pw, "AI DIAGNOSIS RESULT")

    # Result box with colored left border
    y_start = pdf.get_y()
    pdf.set_fill_color(245, 247, 250)
    pdf.rect(10, y_start, pw, 22, 'F')

    # Colored accent bar
    r, g, b = severity_color
    pdf.set_fill_color(r, g, b)
    pdf.rect(10, y_start, 3, 22, 'F')

    pdf.set_xy(16, y_start + 2)
    pdf.set_font("Arial", "B", 14)
    pdf.set_text_color(r, g, b)
    pdf.cell(60, 8, disease)

    pdf.set_xy(16, y_start + 10)
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(*GRAY)
    pdf.cell(60, 6, f"Confidence: {confidence:.1f}%  |  Severity: {severity}")

    # Urgency badge
    pdf.set_xy(pw - 30, y_start + 5)
    pdf.set_font("Arial", "B", 8)
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(*WHITE)
    pdf.cell(30, 8, urgency.upper(), fill=True, align="C")

    pdf.set_text_color(*BLACK)
    pdf.set_y(y_start + 26)

    # ═══════ MODEL CONFIDENCE TABLE ═══════
    _section_header(pdf, pw, "MODEL CONFIDENCE RANKING")

    pdf.set_font("Arial", "B", 9)
    pdf.set_fill_color(*NAVY)
    pdf.set_text_color(*WHITE)
    col_w1 = pw * 0.35
    col_w2 = pw * 0.30
    col_w3 = pw * 0.35
    pdf.cell(col_w1, 7, "CONDITION", border=1, fill=True, align="C")
    pdf.cell(col_w2, 7, "PROBABILITY", border=1, fill=True, align="C")
    pdf.cell(col_w3, 7, "STATUS", border=1, fill=True, align="C", ln=True)

    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(*BLACK)
    for i, (label, prob) in enumerate(predictions):
        pct = prob * 100
        fill = i % 2 == 0
        if fill:
            pdf.set_fill_color(*LIGHT_GRAY)
        status = "DETECTED" if label == disease and pct > 50 else "Unlikely" if pct < 10 else "Possible"
        pdf.cell(col_w1, 7, f"  {label}", border=1, fill=fill)
        pdf.cell(col_w2, 7, f"{pct:.2f}%", border=1, fill=fill, align="C")
        pdf.cell(col_w3, 7, status, border=1, fill=fill, align="C", ln=True)

    pdf.ln(4)

    # ═══════ CLINICAL FINDINGS ═══════
    _section_header(pdf, pw, "CLINICAL FINDINGS")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(pw, 5, details["findings"])
    pdf.ln(3)

    # ═══════ IMAGE COMPARISON ═══════
    _section_header(pdf, pw, "IMAGING ANALYSIS")

    # Save images to temp files
    t1 = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    t2 = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")

    from PIL import Image
    if isinstance(original_image, Image.Image):
        original_image.save(t1.name)
    else:
        cv2.imwrite(t1.name, cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR))

    if isinstance(gradcam_overlay, np.ndarray):
        cv2.imwrite(t2.name, cv2.cvtColor(gradcam_overlay, cv2.COLOR_RGB2BGR))
    else:
        gradcam_overlay.save(t2.name)

    img_y = pdf.get_y()
    img_w = pw * 0.46

    # Labels above images
    pdf.set_font("Arial", "B", 8)
    pdf.set_text_color(*GRAY)
    pdf.set_x(10)
    pdf.cell(img_w, 5, "ORIGINAL CHEST X-RAY", align="C")
    pdf.set_x(10 + pw * 0.54)
    pdf.cell(img_w, 5, "AI GRAD-CAM HEATMAP (LUNG-MASKED)", align="C")
    pdf.ln(2)

    img_y = pdf.get_y()
    pdf.image(t1.name, x=10, y=img_y, w=img_w)
    pdf.image(t2.name, x=10 + pw * 0.54, y=img_y, w=img_w)
    pdf.set_y(img_y + img_w + 5)

    # ═══════ DESCRIPTION ═══════
    _section_header(pdf, pw, "RADIOLOGICAL IMPRESSION")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(pw, 5, details["desc"])
    pdf.ln(3)

    # ═══════ RECOMMENDATIONS ═══════
    _section_header(pdf, pw, "RECOMMENDATIONS")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(50, 50, 50)
    for line in details["recommendation"].split("\n"):
        pdf.cell(pw, 5, line.strip(), ln=True)
    pdf.ln(4)

    # ═══════ PHYSICIAN SECTION ═══════
    _section_header(pdf, pw, "PHYSICIAN ATTESTATION")
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(pw, 5,
        f"The AI model has classified this chest radiograph as {disease} with {confidence:.1f}% confidence. "
        f"This AI-generated analysis is intended to assist clinical decision-making and does not replace "
        f"professional radiological interpretation."
    )
    pdf.ln(8)

    # Signature lines
    pdf.set_font("Arial", "", 9)
    pdf.cell(pw/2, 5, "_" * 35, align="C")
    pdf.cell(pw/2, 5, "_" * 35, align="C", ln=True)
    pdf.set_font("Arial", "B", 9)
    pdf.cell(pw/2, 5, "Reporting Radiologist", align="C")
    pdf.cell(pw/2, 5, "Referring Physician", align="C", ln=True)
    pdf.set_font("Arial", "", 8)
    pdf.set_text_color(*GRAY)
    pdf.cell(pw/2, 4, "Signature & Stamp", align="C")
    pdf.cell(pw/2, 4, "Signature & Stamp", align="C", ln=True)
    pdf.ln(6)

    # ═══════ FOOTER / DISCLAIMER ═══════
    pdf.set_fill_color(*LIGHT_GRAY)
    pdf.rect(10, pdf.get_y(), pw, 18, 'F')
    pdf.set_xy(12, pdf.get_y() + 2)
    pdf.set_font("Arial", "B", 7)
    pdf.set_text_color(*RED[:3] if isinstance(RED, tuple) else RED)
    pdf.cell(pw - 4, 4, "DISCLAIMER", ln=True)
    pdf.set_x(12)
    pdf.set_font("Arial", "", 7)
    pdf.set_text_color(*GRAY)
    pdf.multi_cell(pw - 4, 3.5,
        "This report has been generated by an AI-powered diagnostic system for educational and screening purposes only. "
        "It must NOT be considered as a definitive medical diagnosis. All findings should be correlated clinically "
        "and validated by a qualified radiologist or pulmonologist. The institution bears no liability for clinical "
        "decisions made solely based on this AI report."
    )

    return pdf.output(dest='S').encode('latin-1', errors='replace')


# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────
def _section_header(pdf: FPDF, width: float, title: str):
    """Render a styled section header."""
    pdf.set_fill_color(*DARK_BLUE)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Arial", "B", 10)
    pdf.cell(width, 7, f"  {title}", fill=True, ln=True)
    pdf.set_text_color(*BLACK)
    pdf.ln(2)


def _info_cell(pdf: FPDF, label: str, value: str, width: float, fill: bool, ln: bool = False):
    """Render a patient info cell with label:value format."""
    pdf.set_fill_color(*LIGHT_GRAY)
    pdf.set_font("Arial", "B", 8)
    pdf.set_text_color(*GRAY)
    x = pdf.get_x()
    y = pdf.get_y()
    pdf.cell(width, 4, f"  {label}", fill=fill)
    pdf.set_xy(x, y + 4)
    pdf.set_font("Arial", "", 10)
    pdf.set_text_color(*BLACK)
    h = 6
    pdf.cell(width, h, f"  {value}", border=0)
    if ln:
        pdf.set_xy(x, y + 10)
    else:
        pdf.set_xy(x + width, y)
