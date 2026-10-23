"""
app.py
------
Streamlit web application for the Dental Abnormality Detection System.
Two-stage YOLOv8 pipeline — tooth enumeration + pathology detection.
Optional LLM clinical summary via OpenAI API.

Run locally:
    streamlit run app.py

Optional: set the OPENAI_API_KEY environment variable to enable the
LLM summary without typing the key in the sidebar.

Dataset: DENTEX (Hamamci et al., 2023), CC BY-NC-SA 4.0.
Non-commercial research use only.
Author: Deepa Bharani
"""

import os
import io
import cv2
import tempfile
import numpy as np
import streamlit as st
from PIL import Image
from datetime import datetime

# ── page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DentAI -- Dental Abnormality Detector",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── custom css ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

    :root {
        --bg-primary:   #0a0f14;
        --bg-secondary: #111820;
        --bg-card:      #161e27;
        --accent-teal:  #00c9b1;
        --accent-amber: #f5a623;
        --accent-red:   #e84855;
        --accent-blue:  #4d9de0;
        --text-primary: #e8edf2;
        --text-muted:   #7a8fa6;
        --border:       #1f2d3d;
    }

    .stApp {
        background-color: var(--bg-primary);
        color: var(--text-primary);
        font-family: 'DM Sans', sans-serif;
    }

    #MainMenu, footer, header {visibility: hidden;}

    [data-testid="stSidebar"] {
        background-color: var(--bg-secondary);
        border-right: 1px solid var(--border);
    }

    .hero-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2.8rem;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }

    .hero-accent { color: var(--accent-teal); }

    .hero-subtitle {
        font-size: 1rem;
        color: var(--text-muted);
        font-weight: 300;
        margin-bottom: 2rem;
    }

    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }

    .metric-number {
        font-family: 'DM Serif Display', serif;
        font-size: 2.2rem;
        color: var(--accent-teal);
        line-height: 1;
    }

    .metric-label {
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.3rem;
    }

    .finding-row {
        display: flex;
        align-items: center;
        padding: 0.6rem 0.8rem;
        border-radius: 8px;
        margin-bottom: 0.4rem;
        background: var(--bg-card);
        border-left: 3px solid var(--accent-teal);
    }

    .finding-tooth {
        font-family: 'DM Serif Display', serif;
        font-size: 1.1rem;
        color: var(--accent-teal);
        min-width: 60px;
    }

    .finding-pathology {
        flex: 1;
        font-size: 0.9rem;
        color: var(--text-primary);
    }

    .finding-confidence {
        font-size: 0.8rem;
        color: var(--text-muted);
        font-weight: 500;
    }

    .badge-impacted    { border-left-color: #e84855; }
    .badge-caries      { border-left-color: #f5a623; }
    .badge-periapical  { border-left-color: #4d9de0; }
    .badge-deep-caries { border-left-color: #c44dff; }

    .low-conf-warning {
        background: rgba(245, 166, 35, 0.08);
        border: 1px solid rgba(245, 166, 35, 0.3);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: var(--accent-amber);
        margin-top: 0.5rem;
    }

    .section-header {
        font-family: 'DM Serif Display', serif;
        font-size: 1.2rem;
        color: var(--text-primary);
        border-bottom: 1px solid var(--border);
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }

    .disclaimer {
        background: rgba(232, 72, 85, 0.07);
        border: 1px solid rgba(232, 72, 85, 0.25);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.78rem;
        color: #e88;
        line-height: 1.5;
    }

    .llm-summary {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-top: 3px solid var(--accent-teal);
        border-radius: 10px;
        padding: 1.2rem;
        font-size: 0.9rem;
        line-height: 1.7;
        color: var(--text-primary);
        white-space: pre-wrap;
    }

    .stButton > button {
        background: var(--accent-teal);
        color: #0a0f14;
        border: none;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
        padding: 0.6rem 1.4rem;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: #00e8cc;
        transform: translateY(-1px);
    }

    .stDownloadButton > button {
        background: transparent;
        color: var(--accent-teal);
        border: 1px solid var(--accent-teal);
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.85rem;
        padding: 0.5rem 1.2rem;
    }

    .stDownloadButton > button:hover {
        background: rgba(0, 201, 177, 0.1);
    }

    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary);
        border-radius: 8px;
        gap: 0;
    }

    .stTabs [data-baseweb="tab"] {
        color: var(--text-muted);
        font-family: 'DM Sans', sans-serif;
        font-size: 0.85rem;
    }

    .stTabs [aria-selected="true"] {
        color: var(--accent-teal) !important;
        background: var(--bg-card) !important;
    }

    .tooth-chip {
        display: inline-block;
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.2rem 0.5rem;
        font-size: 0.78rem;
        color: var(--text-muted);
        margin: 0.15rem;
        font-family: 'DM Serif Display', serif;
    }

    .tooth-chip-present {
        border-color: rgba(0, 201, 177, 0.4);
        color: var(--accent-teal);
    }

    .enhancement-info {
        background: rgba(0, 201, 177, 0.06);
        border: 1px solid rgba(0, 201, 177, 0.2);
        border-radius: 8px;
        padding: 0.6rem 0.9rem;
        font-size: 0.8rem;
        color: var(--accent-teal);
        margin-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ── model paths ───────────────────────────────────────────────────────────────
DISEASE_WEIGHTS = os.path.join(
    os.path.dirname(__file__), 'models',
    'disease-yolov8s-100ep-1024_best.pt'
)
ENUM_WEIGHTS = os.path.join(
    os.path.dirname(__file__), 'models',
    'enum-yolov8s-50ep-640_best.pt'
)


# ── load detector (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_detector():
    try:
        from inference import DentalDetector
        if not os.path.exists(DISEASE_WEIGHTS):
            st.error(f"Disease model not found: {DISEASE_WEIGHTS}")
            return None
        if not os.path.exists(ENUM_WEIGHTS):
            st.error(f"Enumeration model not found: {ENUM_WEIGHTS}")
            return None
        return DentalDetector(DISEASE_WEIGHTS, ENUM_WEIGHTS)
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None


def pathology_badge_class(pathology):
    p = pathology.lower()
    if 'impacted'   in p: return 'badge-impacted'
    if 'deep'       in p: return 'badge-deep-caries'
    if 'periapical' in p: return 'badge-periapical'
    return 'badge-caries'


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 0.5rem 0 1.5rem 0;'>
        <div style='font-family: DM Serif Display, serif;
                    font-size: 1.4rem; color: #e8edf2;'>DentAI</div>
        <div style='font-size: 0.75rem; color: #7a8fa6;
                    text-transform: uppercase; letter-spacing: 0.1em;'>
            Dental Analysis System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Detection Settings")

    enum_conf = st.slider(
        "Tooth detection threshold",
        min_value=0.15,
        max_value=0.50,
        value=0.20,
        step=0.05,
        help="Lower = detects more teeth but may include false positives. Recommended: 0.20 for external X-rays, 0.30 for DentEX images."
    )

    disease_conf = st.slider(
        "Pathology detection threshold",
        min_value=0.20,
        max_value=0.70,
        value=0.30,
        step=0.05,
        help="Lower = detects more pathologies but may include false positives. Recommended: 0.25-0.35."
    )

    st.divider()

    st.markdown("### Image Options")

    enhance_contrast = st.checkbox(
        "Enhance contrast (CLAHE)",
        value=False,
        help="Apply contrast enhancement before detection. Recommended for low contrast, underexposed, or external X-rays where teeth are not being detected."
    )

    flip_image = st.checkbox(
        "Flip image horizontally",
        value=False,
        help="Enable if quadrant labels appear swapped. Some machines display images in radiograph perspective instead of patient perspective (common with DROIT/GAUCHE labels on left)."
    )

    st.divider()

    st.markdown("### AI Clinical Summary")

    enable_llm = st.checkbox(
        "Enable AI clinical summary",
        value=False,
        help="Generates a clinical narrative with priority findings using GPT-4o-mini. Requires OpenAI API key."
    )

    openai_key = None
    if enable_llm:
        # check for a key in the environment first
        openai_key = os.environ.get("OPENAI_API_KEY", "")
        if not openai_key:
            openai_key = st.text_input(
                "OpenAI API key",
                type="password",
                placeholder="sk-...",
                help="Your key is used only for this session and never stored"
            )
        else:
            st.caption("API key loaded from environment")
        if not openai_key:
            st.caption("Enter your API key above to enable summaries")

    st.divider()

    st.markdown("### Model Performance")
    st.markdown("""
    <div style='font-size: 0.78rem; color: #7a8fa6; line-height: 1.9;'>
        <b style='color: #e8edf2;'>Disease Model</b><br>
        YOLOv8s · 1024px · 100ep<br>
        mAP50: 0.558 | mAP50-95: 0.363<br>
        <span style='font-size:0.72rem;'>
        Impacted: 0.925 | Caries: 0.474<br>
        Periapical: 0.290 | Deep caries: 0.543
        </span><br><br>
        <b style='color: #e8edf2;'>Enumeration Model</b><br>
        YOLOv8s · 640px · 50ep<br>
        mAP50: 0.942 | mAP50-95: 0.547<br><br>
        <b style='color: #e8edf2;'>Training Data</b><br>
        DENTEX · CC BY-NC-SA 4.0<br>
        705 OPGs · 3,529 annotations
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Known Limitations")
    st.markdown("""
    <div style='font-size: 0.72rem; color: #7a8fa6; line-height: 1.7;'>
        • Performance may drop on X-rays from machines/populations not represented in DentEX training data (domain shift)<br>
        • Severely reduced dentitions may cause quadrant assignment errors<br>
        • Periapical class underrepresented (158 training examples)<br>
        • Try CLAHE + lower tooth threshold for external X-rays
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style='font-size: 0.72rem; color: #7a8fa6; line-height: 1.6;'>
        Built by <b style='color: #e8edf2;'>Deepa Bharani</b><br>
        BDS · Clinical Data Scientist<br><br>
        <a href='https://github.com/deepabharani/dental-panoramic-yolov8'
           style='color: #00c9b1; text-decoration: none;'>
            GitHub Repository
        </a>
    </div>
    """, unsafe_allow_html=True)


# ── main content ──────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-title'>
    Dental <span class='hero-accent'>Abnormality</span> Detector
</div>
<div class='hero-subtitle'>
    Two-stage YOLOv8 pipeline &nbsp;·&nbsp; FDI tooth numbering &nbsp;·&nbsp;
    Pathology detection &nbsp;·&nbsp; Clinical report generation
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='disclaimer'>
    <b>Research Tool Only</b> — This system is developed for educational
    and research purposes. It is not a medical device and must not be used
    for clinical diagnosis or treatment planning. All findings require
    verification by a qualified dental professional.
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── file uploader ─────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a panoramic dental X-ray (OPG)",
    type=["png", "jpg", "jpeg"],
    help="Upload a full panoramic radiograph. Periapical or bitewing X-rays are not supported."
)

if uploaded_file is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-number'>32</div>
            <div class='metric-label'>Tooth classes</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-number'>4</div>
            <div class='metric-label'>Pathology types</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-number'>0.942</div>
            <div class='metric-label'>Enumeration mAP50</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # tips for external x-rays
    st.info(
        "**Tips for best results on external X-rays:**\n\n"
        "- Lower the **tooth detection threshold** to 0.15-0.20 if teeth are being missed\n"
        "- Enable **CLAHE contrast enhancement** for low contrast images\n"
        "- Enable **flip image** if quadrant numbers appear on the wrong side\n"
        "- Lower the **pathology threshold** to 0.25 if pathologies are being missed"
    )

else:
    # load detector
    detector = load_detector()
    if detector is None:
        st.stop()

    # save to temp file using cross-platform path
    temp_dir  = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # flip if needed
    if flip_image:
        img     = cv2.imread(temp_path)
        flipped = cv2.flip(img, 1)
        cv2.imwrite(temp_path, flipped)

    # show original
    st.markdown("<div class='section-header'>Input X-ray</div>",
                unsafe_allow_html=True)

    if enhance_contrast:
        st.markdown("""
        <div class='enhancement-info'>
            CLAHE contrast enhancement will be applied before detection
        </div>
        """, unsafe_allow_html=True)

    if flip_image:
        # show flipped version
        flipped_img = cv2.cvtColor(cv2.imread(temp_path), cv2.COLOR_BGR2RGB)
        st.image(flipped_img, use_container_width=True,
                 caption="Input X-ray (horizontally flipped)")
    else:
        st.image(uploaded_file, use_container_width=True)

    # run inference
    with st.spinner(
        "Analysing X-ray — running tooth enumeration and pathology detection..."
    ):
        try:
            api_key = (
                openai_key
                if (enable_llm and openai_key)
                else None
            )
            results = detector.run(
                temp_path,
                enum_conf        = enum_conf,
                disease_conf     = disease_conf,
                openai_api_key   = api_key,
                enhance_contrast = enhance_contrast
            )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    st.markdown("<br>", unsafe_allow_html=True)

    # summary metrics
    c1, c2, c3, c4 = st.columns(4)
    low_conf_count = len([
        t for t in results['teeth'] if t['confidence'] < 0.50
    ])
    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-number'>{len(results['teeth'])}</div>
            <div class='metric-label'>Teeth detected</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-number'>{len(results['missing'])}</div>
            <div class='metric-label'>Missing teeth</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-number'>{len(results['findings'])}</div>
            <div class='metric-label'>Pathologies found</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        num_color = "#f5a623" if low_conf_count > 0 else "#00c9b1"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-number' style='color:{num_color}'>
                {low_conf_count}
            </div>
            <div class='metric-label'>Low confidence</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # annotated images
    st.markdown("<div class='section-header'>Detection Results</div>",
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Pathology Detection", "Tooth Enumeration"])
    with tab1:
        st.image(
            results['disease_annotated'],
            caption=(
                f"Disease model — threshold {disease_conf:.2f} — "
                "caries, impaction, periapical lesion, deep caries"
            ),
            use_container_width=True
        )
    with tab2:
        st.image(
            results['enum_annotated'],
            caption=(
                f"Enumeration model — threshold {enum_conf:.2f} — "
                "FDI tooth numbering (32 classes)"
            ),
            use_container_width=True
        )

    # tip if few teeth detected
    if len(results['teeth']) < 10:
        st.warning(
            f"Only {len(results['teeth'])} teeth detected. "
            "Try lowering the **tooth detection threshold** in the sidebar "
            "or enabling **CLAHE contrast enhancement** to detect more teeth."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # findings + teeth layout
    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        st.markdown("<div class='section-header'>Pathology Findings</div>",
                    unsafe_allow_html=True)

        if results['findings']:
            for f in sorted(results['findings'], key=lambda x: x['tooth']):
                badge      = pathology_badge_class(f['pathology'])
                conf_color = (
                    "#f5a623" if f['confidence'] < 0.50 else "#7a8fa6"
                )
                st.markdown(f"""
                <div class='finding-row {badge}'>
                    <div class='finding-tooth'>{f['tooth']}</div>
                    <div class='finding-pathology'>{f['pathology']}</div>
                    <div class='finding-confidence'
                         style='color:{conf_color}'>
                        {f['confidence']*100:.0f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success(
                "No pathologies detected above confidence threshold. "
                "Lower the pathology threshold if findings are expected."
            )

        low_conf = [t for t in results['teeth'] if t['confidence'] < 0.50]
        if low_conf:
            low_str = ', '.join(
                f"{t['fdi']} ({t['confidence']*100:.0f}%)"
                for t in sorted(
                    low_conf, key=lambda x: x['confidence']
                )
            )
            st.markdown(f"""
            <div class='low-conf-warning'>
                <b>Low confidence detections — verify clinically:</b><br>
                {low_str}
            </div>
            """, unsafe_allow_html=True)

    with right_col:
        st.markdown("<div class='section-header'>Teeth Present</div>",
                    unsafe_allow_html=True)

        q_names = {
            1: "Upper Right", 2: "Upper Left",
            3: "Lower Left",  4: "Lower Right"
        }
        for quadrant in range(1, 5):
            q_teeth = [
                t for t in results['teeth']
                if t['fdi'].startswith(str(quadrant))
            ]
            if q_teeth:
                st.caption(f"Quadrant {quadrant} — {q_names[quadrant]}")
                chips = ''.join(
                    f"<span class='tooth-chip tooth-chip-present'>"
                    f"{t['fdi']} {t['confidence']*100:.0f}%</span>"
                    for t in sorted(q_teeth, key=lambda x: x['fdi'])
                )
                st.markdown(chips, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-header'>Missing / Not Detected</div>",
            unsafe_allow_html=True
        )

        if results['missing']:
            chips = ''.join(
                f"<span class='tooth-chip'>{t}</span>"
                for t in sorted(results['missing'])
            )
            st.markdown(chips, unsafe_allow_html=True)
            st.caption(
                "Note: 'Missing' includes teeth not detected above "
                "threshold — lower threshold may recover some."
            )
        else:
            st.success("Full dentition detected.")

    st.markdown("<br>", unsafe_allow_html=True)

    # llm summary
    if enable_llm and openai_key:
        st.markdown(
            "<div class='section-header'>AI Clinical Summary</div>",
            unsafe_allow_html=True
        )
        if results['llm_summary']:
            st.markdown(
                f"<div class='llm-summary'>"
                f"{results['llm_summary']}</div>",
                unsafe_allow_html=True
            )
        else:
            st.warning(
                "LLM summary was not generated. Check your API key."
            )
    elif enable_llm and not openai_key:
        st.info(
            "Enter your OpenAI API key in the sidebar "
            "to generate a clinical summary."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # downloads
    st.markdown("<div class='section-header'>Download Report</div>",
                unsafe_allow_html=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dl1, dl2, dl3 = st.columns(3)

    with dl1:
        st.download_button(
            label="Download Full Report",
            data=results['full_report'],
            file_name=f"dental_report_{timestamp}.txt",
            mime="text/plain"
        )
    with dl2:
        disease_pil = Image.fromarray(results['disease_annotated'])
        buf1 = io.BytesIO()
        disease_pil.save(buf1, format='JPEG', quality=95)
        st.download_button(
            label="Download Pathology Image",
            data=buf1.getvalue(),
            file_name=f"pathology_{timestamp}.jpg",
            mime="image/jpeg"
        )
    with dl3:
        enum_pil = Image.fromarray(results['enum_annotated'])
        buf2 = io.BytesIO()
        enum_pil.save(buf2, format='JPEG', quality=95)
        st.download_button(
            label="Download Enumeration Image",
            data=buf2.getvalue(),
            file_name=f"enumeration_{timestamp}.jpg",
            mime="image/jpeg"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class='disclaimer'>
        <b>Disclaimer:</b> This report is generated by an AI research tool
        for educational and research purposes only. It is not a medical device
        and must not be used as the basis for clinical diagnosis or treatment
        decisions. All findings require verification by a qualified dental
        professional. Performance metrics: Disease detection mAP50 0.558,
        Tooth enumeration mAP50 0.942 on DentEX validation set.
        Performance on external X-rays may vary due to domain shift.
        Dataset: DENTEX (Hamamci et al., 2023), CC BY-NC-SA 4.0.
        For non-commercial research use only.
    </div>
    """, unsafe_allow_html=True)
