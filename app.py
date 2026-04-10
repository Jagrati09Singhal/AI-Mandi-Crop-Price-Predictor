import streamlit as st
import pandas as pd
import numpy as np
import os
import base64
import requests
from datetime import datetime

# ── FastAPI backend URL ──
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="AI Mandi", layout="wide", page_icon="🌾")

# Session state
for key, default in [
    ("selected_crop", None),
    ("form_crop", None),
    ("predict_crop", None),
    ("form_type", "Buyer"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

DATA_PATH = "oi_data.csv"
MSP = {"Wheat": 2200, "Rice": 2100, "Mustard": 2400}

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def load_data():
    required_cols = ["type", "name", "crop", "region", "grade", "price", "quantity", "timestamp"]
    if not os.path.exists(DATA_PATH):
        df = pd.DataFrame(columns=required_cols)
        df.to_csv(DATA_PATH, index=False)
        return df
    try:
        df = pd.read_csv(DATA_PATH)
        if df.empty or not all(col in df.columns for col in required_cols):
            df = pd.DataFrame(columns=required_cols)
            df.to_csv(DATA_PATH, index=False)
            return df
        df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0)
        return df
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return pd.DataFrame(columns=required_cols)


def save_data(row):
    df = load_data()
    new = pd.DataFrame([row])
    df = pd.concat([df, new], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)


def get_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""


def speak_hindi(text):
    safe = text.replace("'", "\\'")
    st.components.v1.html(
        f"""
        <script>
        window.speechSynthesis.cancel();
        var u = new SpeechSynthesisUtterance('{safe}');
        u.lang = 'hi-IN';
        window.speechSynthesis.speak(u);
        </script>
        """,
        height=0,
    )


def wap_for_crop(crop):
    df = load_data()
    df = df[df["crop"] == crop]
    if df.empty or df["quantity"].sum() == 0:
        return None
    return round((df["price"] * df["quantity"]).sum() / df["quantity"].sum(), 2)


# ── NEW: call the FastAPI backend for price prediction ──
def fetch_prediction(commodity: str, oi_target: float = None):
    """
    Calls GET /predict/{commodity} on the FastAPI server.
    Returns the parsed JSON response or raises an exception with a readable message.
    """
    params = {}
    if oi_target is not None:
        params["oi_target"] = oi_target

    try:
        resp = requests.get(
            f"{API_BASE}/predict/{commodity}",
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot reach FastAPI server at {API_BASE}. "
            "Make sure you started it with: uvicorn main:app --reload"
        )
    except requests.exceptions.HTTPError as e:
        detail = resp.json().get("detail", str(e))
        raise RuntimeError(f"API error {resp.status_code}: {detail}")
    except requests.exceptions.Timeout:
        raise TimeoutError("FastAPI server took too long to respond (>30s).")


def check_backend_health():
    """Show a sidebar indicator for the FastAPI backend status."""
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        if r.status_code == 200 and r.json().get("status") == "ok":
            return True
    except Exception:
        pass
    return False


# ─────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown(
    """
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Space+Mono:wght@400;700&family=Noto+Sans+Devanagari:wght@400;600;700&display=swap" rel="stylesheet"/>
<style>
*, *::before, *::after { box-sizing: border-box; }
:root {
    --gold:        #F5C842;
    --deep-gold:   #C9960A;
    --green:       #1A6B3A;
    --light-green: #2E9B57;
    --dark:        #0D1A0F;
    --darker:      #070E08;
    --surface:     #122016;
    --surface2:    #1C2E20;
    --text:        #EAF2EC;
    --muted:       #7FA888;
    --red:         #E05A3A;
    --radius:      12px;
}
html, body, [data-testid="stAppViewContainer"] {
    background: var(--darker) !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
}
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid rgba(245,200,66,0.1) !important;
}
/* Target text elements specifically — avoid nuking radio button internals */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: var(--text) !important; }
/* Radio option labels */
[data-testid="stSidebar"] .stRadio label { color: var(--muted) !important; font-size: 0.85rem !important; }
/* Gold accent on the radio circles */
[data-testid="stSidebar"] .stRadio input[type="radio"] { accent-color: var(--gold) !important; }
/* Selected radio label gets gold */
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"]:has(input:checked) label {
    color: var(--gold) !important;
    font-weight: 700 !important;
}
#MainMenu, footer, header { visibility: hidden; }
.stButton > button {
    background: var(--surface2) !important;
    color: var(--muted) !important;
    border: 1.5px solid rgba(255,255,255,0.08) !important;
    border-radius: 999px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s !important;
    width: 100%;
}
.stButton > button:hover {
    border-color: var(--gold) !important;
    color: var(--gold) !important;
    background: rgba(245,200,66,0.08) !important;
}
.stTextInput input, .stNumberInput input, .stSelectbox select {
    background: var(--surface) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
}
.stTextInput input:focus, .stNumberInput input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(245,200,66,0.1) !important;
}
.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: var(--text) !important;
}
.stRadio > div { gap: 0.6rem !important; }
.stRadio label { color: var(--muted) !important; font-size:0.8rem !important; }
/* Ensure radio SVG circles are always visible */
.stRadio svg { color: var(--gold) !important; fill: currentColor !important; }
.stTextInput label, .stNumberInput label, .stSelectbox label, .stRadio label span {
    color: var(--muted) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: 'Space Mono', monospace !important;
}
[data-testid="metric-container"] {
    background: var(--surface) !important;
    border: 1px solid rgba(245,200,66,0.15) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
}
[data-testid="metric-container"] label { color: var(--muted) !important; font-size:0.65rem !important; text-transform:uppercase; letter-spacing:0.1em; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: var(--gold) !important; font-family:'Playfair Display',serif !important; font-size:1.8rem !important; }
[data-testid="metric-container"] [data-testid="stMetricDelta"] { color: var(--light-green) !important; }
hr { border-color: rgba(245,200,66,0.08) !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  HEADER BANNER
# ─────────────────────────────────────────────
img_b64 = get_base64("image_2.jpeg")
bg_style = (
    f"background-image:url('data:image/jpeg;base64,{img_b64}');background-size:cover;background-position:center;"
    if img_b64
    else "background:linear-gradient(135deg,#1A6B3A,#0D1A0F);"
)

df_all = load_data()
total_buyers  = len(df_all[df_all["type"] == "Buyer"])
total_sellers = len(df_all[df_all["type"] == "Seller"])
total_bags    = int(df_all["quantity"].sum()) if not df_all.empty else 0

st.markdown(
    f"""
<div style="{bg_style} border-radius:16px; padding:0; overflow:hidden; margin-bottom:1.5rem; position:relative;">
  <div style="background:linear-gradient(135deg,rgba(7,14,8,0.82),rgba(26,107,58,0.55));padding:2.5rem 2rem;">
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;">
      <div>
        <div style="font-size:0.65rem;letter-spacing:0.2em;color:rgba(245,200,66,0.7);text-transform:uppercase;margin-bottom:0.4rem;">
          🏆 National Hackathon — AgriTech AI
        </div>
        <h1 style="font-family:'Playfair Display',serif;font-size:3rem;font-weight:900;color:#EAF2EC;margin:0;line-height:1;">
          AI <span style="color:#F5C842;">Mandi</span>
        </h1>
        <p style="font-family:'Noto Sans Devanagari',sans-serif;color:#7FA888;margin:0.4rem 0 0;font-size:0.95rem;">
          किसान का डिजिटल बाज़ार — Real-time market intelligence
        </p>
      </div>
      <div style="display:flex;gap:0.8rem;flex-wrap:wrap;">
        <div style="background:rgba(245,200,66,0.1);border:1px solid rgba(245,200,66,0.25);border-radius:999px;padding:0.35rem 1rem;font-size:0.72rem;color:#F5C842;">
          🌾 Wheat MSP ₹2,200
        </div>
        <div style="background:rgba(245,200,66,0.1);border:1px solid rgba(245,200,66,0.25);border-radius:999px;padding:0.35rem 1rem;font-size:0.72rem;color:#F5C842;">
          🍚 Rice MSP ₹2,100
        </div>
        <div style="background:rgba(245,200,66,0.1);border:1px solid rgba(245,200,66,0.25);border-radius:999px;padding:0.35rem 1rem;font-size:0.72rem;color:#F5C842;">
          🟡 Mustard MSP ₹2,400
        </div>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-top:1.8rem;border-top:1px solid rgba(245,200,66,0.1);padding-top:1.5rem;">
      <div style="text-align:center;">
        <div style="font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:900;color:#F5C842;">{total_buyers}</div>
        <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Active Buyers</div>
      </div>
      <div style="text-align:center;">
        <div style="font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:900;color:#F5C842;">{total_sellers}</div>
        <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Active Sellers</div>
      </div>
      <div style="text-align:center;">
        <div style="font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:900;color:#F5C842;">{total_bags:,}</div>
        <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Bags Listed</div>
      </div>
      <div style="text-align:center;">
        <div style="font-family:'Playfair Display',serif;font-size:1.8rem;font-weight:900;color:#F5C842;">3</div>
        <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Mandis</div>
      </div>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  SIDEBAR NAV + backend health indicator
# ─────────────────────────────────────────────
backend_ok = check_backend_health()

with st.sidebar:
    st.markdown("## 🌾 AI Mandi")
    st.caption("किसान का डिजिटल बाज़ार")
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Live Feed", "📥 Open Interest", "📊 Bhav Janein"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**MSP Rates**")
    st.markdown("🌾 Wheat — ₹2,200")
    st.markdown("🍚 Rice — ₹2,100")
    st.markdown("🟡 Mustard — ₹2,400")

    st.divider()
    if backend_ok:
        st.success("🟢 API Online")
    else:
        st.error("🔴 API Offline")
        st.warning("Start backend:\n```\nuvicorn main:app --reload\n```")


# ─────────────────────────────────────────────
#  CROP SELECTOR COMPONENT
# ─────────────────────────────────────────────
def crop_selector(state_key="selected_crop"):
    st.markdown(
        """
    <div style="font-family:'Playfair Display',serif;font-size:1.5rem;font-weight:900;color:#EAF2EC;margin-bottom:0.8rem;">
        फसल चुनें <span style="color:#F5C842;">🌾</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    crops = [("🌾", "गेहूं", "Wheat"), ("🍚", "चावल", "Rice"), ("🟡", "सरसों", "Mustard")]
    cols = st.columns(3)
    for i, (icon, hi, en) in enumerate(crops):
        with cols[i]:
            msp = MSP[en]
            label = f"{icon} {hi}\n({en}) — ₹{msp:,}"
            if st.button(label, key=f"crop_{state_key}_{en}"):
                st.session_state[state_key] = en
                speak_hindi(
                    f"आपने {'गेहूं' if en=='Wheat' else 'चावल' if en=='Rice' else 'सरसों'} चुना है"
                )
                st.rerun()

    crop = st.session_state[state_key]
    if crop:
        wap = wap_for_crop(crop)
        wap_txt = f"₹{wap:,.2f}" if wap else "No data yet"
        msp_val = MSP[crop]
        signal_color = "#2E9B57" if (wap and wap >= msp_val) else "#E05A3A"
        signal_text  = "📈 Above MSP — Favourable" if (wap and wap >= msp_val) else "📉 Below MSP — Caution"
        st.markdown(
            f"""
        <div style="background:linear-gradient(135deg,rgba(26,107,58,0.25),rgba(245,200,66,0.08));
                    border:1px solid rgba(245,200,66,0.2);border-radius:12px;
                    padding:1rem 1.5rem;margin:1rem 0;
                    display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.8rem;">
          <div>
            <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.12em;">Selected Crop</div>
            <div style="font-family:'Noto Sans Devanagari',sans-serif;font-size:1.1rem;font-weight:700;color:#EAF2EC;">
              {'🌾 गेहूं' if crop=='Wheat' else '🍚 चावल' if crop=='Rice' else '🟡 सरसों'} ({crop})
            </div>
          </div>
          <div>
            <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.12em;">Live WAP</div>
            <div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:900;color:#F5C842;">{wap_txt}</div>
          </div>
          <div style="background:rgba(0,0,0,0.2);border-radius:999px;padding:0.3rem 0.9rem;
                      font-size:0.7rem;color:{signal_color};border:1px solid {signal_color}40;">
            {signal_text}
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    return crop


# ═══════════════════════════════════════════════
#  PAGE: HOME — LIVE FEED
# ═══════════════════════════════════════════════
if page == "🏠 Live Feed":
    st.markdown(
        """
    <h2 style="font-family:'Playfair Display',serif;font-size:2rem;font-weight:900;color:#EAF2EC;margin-bottom:0.3rem;">
        Live <span style="color:#F5C842;">Proposals</span>
    </h2>
    <p style="color:#7FA888;font-size:0.78rem;margin-bottom:1.5rem;">Real-time buyer & seller interest from mandis across India</p>
    """,
        unsafe_allow_html=True,
    )

    crop = crop_selector("selected_crop")
    df = load_data()

    if crop:
        df_crop = df[df["crop"] == crop]
        if df_crop.empty:
            st.markdown(
                f"""
            <div style="text-align:center;padding:3rem;background:var(--surface);border-radius:12px;border:1px dashed rgba(255,255,255,0.08);">
              <div style="font-size:3rem;margin-bottom:0.8rem;opacity:0.4;">📭</div>
              <div style="font-family:'Noto Sans Devanagari',sans-serif;color:#7FA888;">{crop} के लिए कोई प्रस्ताव नहीं मिला</div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            total_qty = df_crop["quantity"].sum()
            wap = (df_crop["price"] * df_crop["quantity"]).sum() / total_qty if total_qty > 0 else 0
            msp_val = MSP[crop]
            above = wap >= msp_val
            st.markdown(
                f"""
            <div style="background:linear-gradient(135deg,rgba(46,155,87,0.2),rgba(26,107,58,0.1));
                        border:1px solid rgba(46,155,87,0.35);border-radius:12px;
                        padding:1.2rem 1.8rem;margin-bottom:1.5rem;
                        display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;">
              <div>
                <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.15em;">🟢 Demand Zone (WAP)</div>
                <div style="font-family:'Playfair Display',serif;font-size:2.2rem;font-weight:900;color:#F5C842;">₹{wap:,.2f}</div>
              </div>
              <div style="font-size:0.75rem;color:#7FA888;max-width:260px;">
                MSP: ₹{msp_val:,} &nbsp;|&nbsp;
                {'<span style="color:#2E9B57;">▲ WAP above MSP — Good time to sell</span>' if above else '<span style="color:#E05A3A;">▼ WAP below MSP — Consider holding</span>'}
              </div>
              <div>
                <div style="font-size:0.6rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.12em;">Total Listings</div>
                <div style="font-size:1.2rem;font-weight:700;color:#EAF2EC;">{len(df_crop)} proposals</div>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            cols = st.columns(2)
            for i, (_, row) in enumerate(df_crop.iterrows()):
                is_buyer   = row["type"] == "Buyer"
                type_color = "#2E9B57" if is_buyer else "#E05A3A"
                type_bg    = "rgba(46,155,87,0.12)" if is_buyer else "rgba(224,90,58,0.12)"
                type_label = "🟢 BUYER" if is_buyer else "🔴 SELLER"
                with cols[i % 2]:
                    st.markdown(
                        f"""
                    <div style="background:#122016;border:1px solid rgba(255,255,255,0.06);
                                border-radius:12px;padding:1.2rem;margin-bottom:1rem;">
                      <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.9rem;">
                        <div style="font-weight:700;color:#EAF2EC;font-size:0.95rem;">👤 {row['name']}</div>
                        <span style="background:{type_bg};color:{type_color};font-size:0.6rem;
                                     font-weight:700;padding:0.2rem 0.6rem;border-radius:999px;
                                     letter-spacing:0.1em;">{type_label}</span>
                      </div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.6rem;">
                        <div>
                          <div style="font-size:0.58rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Price</div>
                          <div style="color:#F5C842;font-size:1.1rem;font-weight:700;">₹{int(row['price']):,}</div>
                        </div>
                        <div>
                          <div style="font-size:0.58rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Quantity</div>
                          <div style="font-size:0.9rem;font-weight:700;color:#EAF2EC;">{int(row['quantity'])} bags</div>
                        </div>
                        <div>
                          <div style="font-size:0.58rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Grade</div>
                          <div style="font-size:0.9rem;color:#EAF2EC;">{row.get('grade','A')}</div>
                        </div>
                        <div>
                          <div style="font-size:0.58rem;color:#7FA888;text-transform:uppercase;letter-spacing:0.1em;">Mandi</div>
                          <div style="font-size:0.9rem;color:#EAF2EC;">📍 {row['region']}</div>
                        </div>
                      </div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )


# ═══════════════════════════════════════════════
#  PAGE: OPEN INTEREST
# ═══════════════════════════════════════════════
elif page == "📥 Open Interest":
    st.markdown(
        """
    <h2 style="font-family:'Playfair Display',serif;font-size:2rem;font-weight:900;color:#EAF2EC;margin-bottom:0.3rem;">
        Add <span style="color:#F5C842;">Interest</span>
    </h2>
    <p style="color:#7FA888;font-size:0.78rem;margin-bottom:1.5rem;">रुचि दर्ज करें — Register your buy/sell proposal</p>
    """,
        unsafe_allow_html=True,
    )

    interest_type = st.radio("Type / प्रकार", ["Buyer", "Seller"], horizontal=True)
    st.session_state.form_type = interest_type
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    crop = crop_selector("form_crop")
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("नाम (Name)", placeholder="e.g. Ramesh Patel")
    with col2:
        region = st.selectbox("📍 मंडी", ["Gujarat", "Punjab", "MP", "Rajasthan", "UP"])

    col3, col4 = st.columns(2)
    with col3:
        price = st.number_input("Price (₹/quintal)", value=2200, min_value=1)
    with col4:
        qty = st.number_input("Quantity (bags)", value=50, min_value=1)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    if st.button("✅ Submit / दर्ज करें", key="submit_btn"):
        if crop and name.strip():
            save_data(
                {
                    "type": interest_type,
                    "name": name.strip(),
                    "crop": crop,
                    "region": region,
                    "grade": "A",
                    "price": price,
                    "quantity": qty,
                    "timestamp": datetime.now().isoformat(),
                }
            )
            speak_hindi("आपका डेटा सेव हो गया है")
            st.markdown(
                """
            <div style="background:rgba(46,155,87,0.15);border:1px solid rgba(46,155,87,0.35);
                        border-radius:10px;padding:1rem 1.5rem;color:#2E9B57;font-size:0.85rem;margin-top:1rem;">
              ✅ Data Saved! आपका डेटा सेव हो गया है
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.rerun()
        else:
            st.markdown(
                """
            <div style="background:rgba(224,90,58,0.15);border:1px solid rgba(224,90,58,0.35);
                        border-radius:10px;padding:1rem 1.5rem;color:#E05A3A;font-size:0.85rem;margin-top:1rem;">
              ❌ Missing Details — नाम और फसल दर्ज करें
            </div>
            """,
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════
#  PAGE: BHAV JANEIN  ← calls FastAPI via HTTP
# ═══════════════════════════════════════════════
elif page == "📊 Bhav Janein":
    st.markdown(
        """
    <h2 style="font-family:'Playfair Display',serif;font-size:2rem;font-weight:900;color:#EAF2EC;margin-bottom:0.3rem;">
        भाव <span style="color:#F5C842;">जानें</span>
    </h2>
    <p style="color:#7FA888;font-size:0.78rem;margin-bottom:1.5rem;">AI-powered price prediction based on real market data</p>
    """,
        unsafe_allow_html=True,
    )

    crop = crop_selector("predict_crop")

    if crop:
        if st.button("🔍 Predict भाव / भाव जानें", key="predict_btn"):
            if not backend_ok:
                st.error(
                    "FastAPI backend is offline. "
                    "Start it first:\n\n`uvicorn main:app --reload`"
                )
            else:
                with st.spinner("Fetching prediction from AI engine..."):
                    try:
                        result = fetch_prediction(crop)

                        final_price    = int(result["avg_predicted_price"])
                        recommendation = result["recommendation"]
                        # Translate to Hindi
                        rec_hindi = "रोकें (Hold)" if recommendation == "HOLD" else "बेचें (Sell)"
                        forecast_rows  = result["forecast"]

                    except Exception as e:
                        st.error(f"Prediction Error: {e}")
                        final_price   = MSP[crop]
                        rec_hindi     = "डाटा उपलब्ध नहीं है"
                        forecast_rows = []

                msp_val   = MSP[crop]
                wap       = wap_for_crop(crop)
                delta     = final_price - msp_val
                delta_str = f"+₹{delta:,}" if delta >= 0 else f"-₹{abs(delta):,}"

                speak_hindi(
                    f"{'गेहूं' if crop=='Wheat' else 'चावल' if crop=='Rice' else 'सरसों'} "
                    f"का अनुमानित भाव {final_price} रुपये है। हमारी सलाह है {rec_hindi}।"
                )

                # Prediction card
                st.markdown(
                    f"""
                <div style="background:linear-gradient(135deg,#122016,#1C2E20);
                            border:1px solid rgba(245,200,66,0.2);border-radius:20px;
                            padding:2.5rem;text-align:center;margin:1.5rem 0;
                            position:relative;overflow:hidden;">
                  <div style="position:absolute;top:-60px;left:50%;transform:translateX(-50%);
                              width:280px;height:280px;border-radius:50%;
                              background:radial-gradient(circle,rgba(245,200,66,0.07),transparent 70%);
                              pointer-events:none;"></div>
                  <div style="font-size:0.65rem;color:#7FA888;text-transform:uppercase;
                              letter-spacing:0.2em;margin-bottom:0.5rem;">
                    Predicted Price — {crop}
                  </div>
                  <div style="font-family:'Playfair Display',serif;font-size:5rem;font-weight:900;
                              color:#F5C842;line-height:1;margin:0.5rem 0;">
                    ₹{final_price:,}
                  </div>
                  <div style="font-size:0.75rem;color:#7FA888;margin-bottom:1.5rem;">
                    MSP: ₹{msp_val:,} &nbsp;|&nbsp;
                    <span style="color:{'#2E9B57' if delta>=0 else '#E05A3A'};">
                      {delta_str} vs MSP
                    </span>
                    {'&nbsp;|&nbsp; WAP: ₹' + f'{wap:,.2f}' if wap else ''}
                  </div>
                  <div style="background:rgba(46,155,87,0.15);border:1px solid rgba(46,155,87,0.3);
                              border-radius:10px;padding:1rem 1.5rem;display:inline-block;
                              font-family:'Noto Sans Devanagari',sans-serif;font-size:1.1rem;color:#2E9B57;">
                    💡 सलाह: {rec_hindi}
                  </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                # Metrics row
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Price", f"₹{final_price:,}", delta_str)
                m2.metric("MSP", f"₹{msp_val:,}")
                m3.metric("Live WAP", f"₹{wap:,.2f}" if wap else "No data", "From CSV")

                # 7-day forecast table
                if forecast_rows:
                    st.markdown(
                        """
                    <div style="margin-top:1.5rem;font-size:0.7rem;color:#7FA888;
                                text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;">
                      📅 7-Day Forecast
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )
                    forecast_df = pd.DataFrame(forecast_rows)
                    forecast_df.columns = ["Date", "Predicted Price (₹)"]
                    st.dataframe(forecast_df, use_container_width=True, hide_index=True)