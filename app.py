import math
import joblib
import streamlit as st

# =========================================================
# Page config
# =========================================================
st.set_page_config(
    page_title="High-Risk Prediction of Central Lymph Node Metastasis in Thyroid Cancer",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# Load assets
# =========================================================
@st.cache_resource
def load_assets():
    model_params = joblib.load("thyroid_model_params.pkl")
    numerical_features = joblib.load("thyroid_numerical_features.pkl")
    categorical_features = joblib.load("thyroid_categorical_features.pkl")
    return model_params, numerical_features, categorical_features

model_params, numerical_features, categorical_features = load_assets()

APP_TITLE = "High-Risk Prediction of Central Lymph Node Metastasis in Thyroid Cancer"
APP_SUBTITLE = "Preoperative Web-Based Risk Assessment Tool"

INTERCEPT = model_params["intercept"]
CUTOFF = model_params["cutoff"]

CTIRADS_COEF = model_params["ctirads_coef"]
MARGIN_CONTOUR_COEF = model_params["margin_contour_coef"]
COEF_TUMOR_MAX_DIAMETER = model_params["coef_tumor_max_diameter"]
COEF_RADSCORE = model_params["coef_radscore"]

# =========================================================
# Style
# =========================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #020617 0%, #0f172a 45%, #111827 100%);
        color: #e5e7eb;
    }

    .main-title {
        font-size: 2.55rem;
        font-weight: 800;
        line-height: 1.08;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, #f472b6 0%, #22d3ee 50%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sub-title {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin-bottom: 1.3rem;
    }

    .glass-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 20px;
        padding: 22px 22px 18px 22px;
        box-shadow: 0 10px 35px rgba(0,0,0,0.35);
        backdrop-filter: blur(12px);
        margin-bottom: 18px;
    }

    .metric-value {
        font-size: 2.8rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 4px;
        margin-bottom: 6px;
    }

    .muted {
        color: #94a3b8;
        font-size: 0.95rem;
    }

    .high-risk-box {
        background: linear-gradient(135deg, rgba(127,29,29,0.92), rgba(153,27,27,0.85));
        border: 1px solid rgba(254,202,202,0.18);
        border-radius: 18px;
        padding: 18px;
        color: #fee2e2;
        margin-top: 12px;
    }

    .low-risk-box {
        background: linear-gradient(135deg, rgba(6,78,59,0.92), rgba(6,95,70,0.84));
        border: 1px solid rgba(167,243,208,0.16);
        border-radius: 18px;
        padding: 18px;
        color: #d1fae5;
        margin-top: 12px;
    }

    .disclaimer-box {
        background: rgba(30,41,59,0.82);
        border-left: 5px solid #f59e0b;
        border-radius: 14px;
        padding: 16px 18px;
        color: #f8fafc;
        margin-top: 18px;
    }

    .footer-note {
        color: #94a3b8;
        font-size: 0.88rem;
        margin-top: 8px;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 14px;
        font-weight: 700;
        border: none;
        background: linear-gradient(90deg, #8b5cf6 0%, #06b6d4 55%, #10b981 100%);
        color: white;
        padding: 0.72rem 1rem;
        box-shadow: 0 8px 25px rgba(59,130,246,0.25);
    }

    div.stButton > button:hover {
        filter: brightness(1.05);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# Functions
# =========================================================
def logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))

def predict_probability(ctirads_subclass: str, margin_contour: str, tumor_max_diameter: float, radscore: float) -> float:
    linear_predictor = (
        INTERCEPT
        + CTIRADS_COEF[ctirads_subclass]
        + MARGIN_CONTOUR_COEF[margin_contour]
        + COEF_TUMOR_MAX_DIAMETER * tumor_max_diameter
        + COEF_RADSCORE * radscore
    )
    return logistic(linear_predictor)

def risk_label(prob: float, cutoff: float) -> str:
    return "High risk" if prob >= cutoff else "Low risk"

# =========================================================
# Header
# =========================================================
st.markdown(f"<div class='main-title'>{APP_TITLE}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='sub-title'>{APP_SUBTITLE}</div>", unsafe_allow_html=True)

left, right = st.columns([1.2, 1])

# =========================================================
# Input panel
# =========================================================
with left:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### Patient Inputs")

    c1, c2 = st.columns(2)

    with c1:
        ctirads_subclass = st.selectbox(
            "C-TIRADS 4 Subclass",
            options=["4A", "4B", "4C"],
            index=1
        )

        tumor_max_diameter = st.number_input(
            "Tumor Maximum Diameter (cm)",
            min_value=0.0,
            max_value=10.0,
            value=1.20,
            step=0.10,
            format="%.2f"
        )

    with c2:
        margin_contour = st.selectbox(
            "Margin Contour",
            options=["Regular", "Irregular"],
            index=1
        )

        radscore = st.number_input(
            "Rad-score",
            min_value=-10.0,
            max_value=10.0,
            value=0.50,
            step=0.01,
            format="%.2f"
        )

    predict_btn = st.button("Estimate Risk")
    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# Output panel
# =========================================================
with right:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### Risk Estimation")

    if predict_btn:
        probability = predict_probability(
            ctirads_subclass=ctirads_subclass,
            margin_contour=margin_contour,
            tumor_max_diameter=tumor_max_diameter,
            radscore=radscore
        )

        risk_group = risk_label(probability, CUTOFF)

        st.markdown(
            "<div class='muted'>Estimated probability of high-risk central lymph node metastasis</div>",
            unsafe_allow_html=True
        )
        st.markdown(f"<div class='metric-value'>{probability:.1%}</div>", unsafe_allow_html=True)
        st.progress(min(int(probability * 100), 100))

        c3, c4 = st.columns(2)
        with c3:
            st.metric("Risk Category", risk_group)
        with c4:
            st.metric("Decision Threshold", f"{CUTOFF:.2f}")

        if risk_group == "High risk":
            st.markdown(
                """
                <div class='high-risk-box'>
                    <b>Clinical note:</b><br>
                    The current result suggests a higher estimated probability of high-risk central lymph node metastasis.<br><br>
                    Please seek formal evaluation by a qualified clinician or thyroid specialist as soon as possible.
                    This calculator should not be used as a substitute for professional medical assessment.
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div class='low-risk-box'>
                    <b>Clinical note:</b><br>
                    The current result suggests a lower estimated probability of high-risk central lymph node metastasis.<br><br>
                    Even so, imaging review, clinical follow-up, and physician evaluation remain important.
                    Do not make medical decisions based on this calculator alone.
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        st.markdown(
            "<div class='muted'>Enter the variables and click <b>Estimate Risk</b> to generate a prediction.</div>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# Notes and disclaimer
# =========================================================
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
st.markdown("### Intended Use")
st.write(
    "This calculator is a web-based reference tool for estimating the probability of high-risk central lymph node metastasis "
    "based on selected preoperative clinical and radiomic variables."
)

st.markdown(
    """
    <div class='disclaimer-box'>
        <b>Disclaimer</b><br>
        This calculator is provided for research and non-diagnostic reference only.
        It does not establish a diagnosis, does not replace physician judgment, and should not be used as the sole basis
        for treatment decisions. Patients should seek timely consultation with licensed medical professionals for formal
        diagnosis and management.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    "<div class='footer-note'>Seeking professional medical care is always more important than calculator output.</div>",
    unsafe_allow_html=True
)
st.markdown("</div>", unsafe_allow_html=True)