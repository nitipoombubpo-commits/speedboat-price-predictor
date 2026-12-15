# -*- coding: utf-8 -*-
"""
⚓ VelocityHull AI • Speedboat Valuation – ระบบประเมินราคาเรือสปีดโบ๊ทมือสอง
รัน:  streamlit run app_4.py
ต้องมีไฟล์ speedboat_stacking_model.joblib อยู่โฟลเดอร์เดียวกัน
(ถ้ามี banner.jpg ในโฟลเดอร์เดียวกัน จะใช้เป็นรูปแบนเนอร์อัตโนมัติ)
"""
import os
import base64
from datetime import datetime
from io import BytesIO

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# ค่าคงที่ / การตั้งค่า
# ----------------------------------------------------------------------------
MODEL_FILE = "speedboat_stacking_model.joblib"
BANNER_FILE = "banner.jpg"
BANNER_FALLBACK_URL = (
    "https://images.pexels.com/photos/31663117/pexels-photo-31663117/"
    "free-photo-of-aerial-view-of-speedboat-on-turquoise-sea.jpeg"
    "?auto=compress&cs=tinysrgb&w=1600"
)
REF_YEAR = 2025          # ปีอ้างอิงที่ใช้คำนวณ boat_age = REF_YEAR - year (ปรับให้ตรงกับตอนเทรน)
MAE_BAHT = 129_060       # MAE จริงของ Stacking (Test set จาก Colab = 129,060.28)
R2_TEST = 0.9851

FEATURES = [
    "brand", "model", "year", "boat_age", "length_ft", "beam_ft",
    "hull_material", "engine_type", "engine_brand", "number_of_engines",
    "horsepower_total", "engine_hours", "fuel_type", "condition_score",
    "maintenance_record", "trailer_included", "gps_included",
]
BIN_COLS = ["maintenance_record", "trailer_included", "gps_included"]

DEFAULT_CATS = {
    "brand": ["Sea Ray", "Cobalt", "Quicksilver", "Bayliner", "Chaparral",
              "MasterCraft", "Malibu", "Yamaha", "Boston Whaler", "Regal"],
    "hull_material": ["Fiberglass", "Aluminum", "Composite", "Steel", "Wood"],
    "engine_type": ["Outboard", "Inboard", "Sterndrive", "Jet"],
    "engine_brand": ["Mercury", "Yamaha", "Volvo Penta", "MerCruiser",
                     "Honda", "Suzuki", "Evinrude"],
    "fuel_type": ["Gasoline", "Diesel", "Electric"],
}

PRESETS = {
    "Sea Ray SPX 210": dict(
        f_brand="Sea Ray", f_model="SPX 210", f_year=2018, f_length=21.0,
        f_beam=8.5, f_hull="Fiberglass", f_engtype="Sterndrive",
        f_engbrand="MerCruiser", f_nengines=1, f_hp=250, f_hours=300,
        f_fuel="Gasoline", f_cond=8.0, f_maint=True, f_trailer=True, f_gps=True),
    "Cobalt R5": dict(
        f_brand="Cobalt", f_model="R5", f_year=2020, f_length=22.5,
        f_beam=8.5, f_hull="Fiberglass", f_engtype="Sterndrive",
        f_engbrand="Volvo Penta", f_nengines=1, f_hp=350, f_hours=200,
        f_fuel="Gasoline", f_cond=9.0, f_maint=True, f_trailer=True, f_gps=True),
    "Quicksilver Activ 675": dict(
        f_brand="Quicksilver", f_model="Activ 675", f_year=2021, f_length=22.0,
        f_beam=8.0, f_hull="Fiberglass", f_engtype="Outboard",
        f_engbrand="Mercury", f_nengines=1, f_hp=150, f_hours=150,
        f_fuel="Gasoline", f_cond=8.0, f_maint=True, f_trailer=False, f_gps=False),
}

# คู่ brand -> model ที่ไม่ซ้ำ (สร้างจาก speedboat_inputs_200rows_with_asking_price.xlsx)
BRAND_MODELS_RAW = {
    'Axis': ['A20', 'A22', 'T22', 'T23'],
    'Bayliner': ['DX2000', 'DX2250', 'Element E21', 'VR4', 'VR5'],
    'Boston Whaler': ['190 Montauk', '210 Montauk', '230 Vantage', '240 Vantage'],
    'Chaparral': ['21 SSI', '23 SSI', '246 SSi', '287 SSX', 'H2O 21 Sport'],
    'Cobalt': ['220S', '240', '262', 'R3', 'R5', 'R6'],
    'Four Winns': ['H180', 'H190', 'H210', 'H230', 'HD200', 'HD240'],
    'Glastron': ['GT185', 'GT205', 'GT225', 'GTS205'],
    'Malibu': ['M220', 'Response TXi', 'Wakesetter 23 LSV'],
    'MasterCraft': ['NXT20', 'NXT22', 'XStar', 'XT22', 'XT23'],
    'Monterey': ['224FS', '238SS', '258SS', 'M22'],
    'Quicksilver': ['Activ 555', 'Activ 605', 'Activ 675', 'Activ 755'],
    'Regal': ['1900 ES', '2000 ES', '2100 RX', '2300 RX', 'LS2', 'LS4'],
    'Scarab': ['165 ID', '195 ID', '215 ID'],
    'Sea Ray': ['SDX 250', 'SPX 190', 'SPX 210', 'SPX 230', 'Sundeck 240'],
    'Yamaha': ['242 Limited S', '275 SD', 'AR210', 'AR240', 'SX190', 'SX210', 'SX240'],
}

# คู่ engine_brand -> engine_type ที่พบจริงในชุดข้อมูล (crosstab ของ speedboat_inputs_200rows_with_asking_price.xlsx)
ENGINE_TYPES_RAW = {
    'Honda': ['outboard'],
    'MerCruiser': ['inboard', 'sterndrive'],
    'Mercury': ['outboard'],
    'Rotax': ['jet'],
    'Suzuki': ['outboard'],
    'Volvo Penta': ['inboard', 'sterndrive'],
    'Yamaha': ['inboard', 'jet', 'outboard'],
}

# ผลทดสอบจริงจาก Colab (Test set, train_size=0.8, random_state=42): (ชื่อโมเดล, Test R², MAE บาท)
MODEL_RESULTS = [
    ("Lasso", 0.9852, 126641.43),
    ("Stacking Ensemble", 0.9851, 129060.28),
    ("Ridge", 0.9834, 132233.26),
    ("Linear Regression", 0.9805, 144339.71),
    ("Voting Ensemble", 0.9793, 147776.74),
    ("Gradient Boosting", 0.9334, 252580.63),
    ("Random Forest", 0.8700, 345700.00),
]
MAIN_MODEL_NAME = "Stacking Ensemble"

st.set_page_config(page_title="VelocityHull AI • Speedboat Valuation", page_icon="🚤",
                   layout="wide", initial_sidebar_state="expanded")


# ----------------------------------------------------------------------------
# ฟังก์ชันช่วย
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="กำลังโหลดโมเดล...")
def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, MODEL_FILE), MODEL_FILE):
        if os.path.exists(p):
            return joblib.load(p)
    return None


def _collect(trans, cols, out, depth=0):
    if depth > 6:
        return
    if hasattr(trans, "categories_") and isinstance(cols, (list, tuple, np.ndarray)):
        cols = list(cols)
        if len(cols) == len(trans.categories_):
            for c, cats in zip(cols, trans.categories_):
                if isinstance(c, str):
                    out[c] = [str(x) for x in cats]
    if hasattr(trans, "steps"):
        for _, step in trans.steps:
            _collect(step, cols, out, depth + 1)


def _walk(obj, out, depth=0):
    if depth > 6 or obj is None:
        return
    if hasattr(obj, "transformers_"):
        for _, trans, cols in obj.transformers_:
            if isinstance(trans, str):
                continue
            _collect(trans, cols, out)
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _walk(step, out, depth + 1)
    for attr in ("estimators_", "estimators"):
        ests = getattr(obj, attr, None)
        if isinstance(ests, (list, tuple)):
            for e in ests:
                _walk(e[1] if isinstance(e, tuple) else e, out, depth + 1)
    _walk(getattr(obj, "final_estimator_", None), out, depth + 1)


@st.cache_data(show_spinner=False)
def _detect_categories(_model):
    out = {}
    try:
        _walk(_model, out)
    except Exception:
        pass
    return out


def img_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def to_bin(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return 0
    if isinstance(v, str):
        return 1 if v.strip().lower() in {"yes", "y", "true", "1", "ใช่", "มี"} else 0
    try:
        return 1 if float(v) != 0 else 0
    except Exception:
        return 0


def baht(x):
    return f"{x:,.2f}"


def show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def predict_rows(model, rows):
    df = pd.DataFrame(rows)[FEATURES]
    return np.clip(np.asarray(model.predict(df), dtype=float), 0, None)


def analyze(d):
    pos, warn = [], []
    h, c, age = d["engine_hours"], d["condition_score"], d["boat_age"]
    if h <= 300:
        pos.append(f"ชั่วโมงเครื่องต่ำมาก ({h:,.0f} ชม.) เครื่องยังใหม่")
    elif h >= 1000:
        warn.append(f"ชั่วโมงเครื่องสูง ({h:,.0f} ชม.) ควรตรวจสภาพเครื่องละเอียด")
    if c >= 8:
        pos.append(f"สภาพโดยรวมดีเยี่ยม (คะแนน {c:.1f})")
    elif c <= 5:
        warn.append(f"คะแนนสภาพค่อนข้างต่ำ ({c:.1f}) อาจต้องซ่อมบำรุงเพิ่ม")
    if d["maintenance_record"] == 1:
        pos.append("มีประวัติซ่อมบำรุงครบ เพิ่มความน่าเชื่อถือ")
    else:
        warn.append("ไม่มีประวัติซ่อมบำรุง ผู้ซื้ออาจต่อรองราคาลง")
    if d["trailer_included"] == 1:
        pos.append("แถมเทรลเลอร์ ช่วยเพิ่มมูลค่า")
    if d["gps_included"] == 1:
        pos.append("ติดตั้ง GPS มาให้")
    if age <= 5:
        pos.append(f"เรืออายุน้อย ({age} ปี)")
    elif age >= 15:
        warn.append(f"เรืออายุมาก ({age} ปี) มูลค่าอาจลดลงตามอายุ")
    if d["number_of_engines"] >= 2:
        pos.append(f"เครื่องยนต์ {d['number_of_engines']} เครื่อง ความปลอดภัยและกำลังสูง")
    if d["length_ft"] > 0 and d["horsepower_total"] / d["length_ft"] >= 12:
        pos.append("กำลังเครื่องต่อความยาวสูง เหมาะกับสายสปีด")
    return pos, warn


# ----------------------------------------------------------------------------
# CSS + Hero
# ----------------------------------------------------------------------------
CSS = """
<style>
.stApp { background: linear-gradient(180deg,#f2f7fc 0%,#e8f0f9 100%); }
.block-container { padding-top: 1.2rem; max-width: 1250px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b2545 0%,#13315c 100%); }
section[data-testid="stSidebar"] * { color: #eaf2ff; }
section[data-testid="stSidebar"] div[data-baseweb="select"] * { color: #0b2545 !important; }
.hero { border-radius: 22px; padding: clamp(28px, 5vw, 56px) clamp(20px, 4vw, 48px); margin-bottom: 22px; color: #fff;
  background-size: cover; background-position: right center;
  box-shadow: 0 14px 40px rgba(11,37,69,.35); }
.hero h1 { font-size: clamp(1.6rem, 4.5vw, 2.5rem); line-height: 1.2; overflow-wrap: anywhere; margin: 0 0 8px 0; color:#fff; font-weight: 800; }
.hero p { font-size: clamp(.95rem, 2.2vw, 1.1rem); max-width: 560px; opacity: .95; margin: 0 0 16px 0; }
.badge { display:inline-block; padding: 5px 14px; margin: 0 8px 6px 0; border-radius: 999px;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  font-size: .85rem; backdrop-filter: blur(4px); }
.kcard { border-radius: 20px; padding: 24px 22px; color: #fff; min-height: 165px;
  box-shadow: 0 10px 26px rgba(0,0,0,.18); transition: transform .25s, box-shadow .25s; }
.kcard:hover { transform: translateY(-6px); box-shadow: 0 18px 36px rgba(0,0,0,.26); }
.kcard .t { font-size: .95rem; opacity: .92; font-weight: 600; }
.kcard .v { font-size: clamp(1.3rem, 2.2vw + .6rem, 1.75rem); overflow-wrap: anywhere; font-weight: 800; margin: 10px 0 6px 0; line-height: 1.25; }
.kcard .s { font-size: .82rem; opacity: .85; }
.c1 { background: linear-gradient(135deg,#0077b6,#00b4d8); }
.c2 { background: linear-gradient(135deg,#f77f00,#fcbf49); }
.c3 { background: linear-gradient(135deg,#2a9d8f,#52b788); }
.panel { background:#fff; border-radius: 18px; padding: 18px 22px;
  box-shadow: 0 6px 20px rgba(11,37,69,.08); margin-bottom: 14px; }
.hl-pos { background:#e8f8ef; border-left:5px solid #2a9d8f; padding:9px 14px;
  border-radius:10px; margin:6px 0; color:#14532d; }
.hl-warn { background:#fff4e5; border-left:5px solid #f77f00; padding:9px 14px;
  border-radius:10px; margin:6px 0; color:#7c3a00; }
.sbox { background: rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.22);
  border-radius: 14px; padding: 14px 16px; line-height: 1.75; font-size:.9rem; }
div.stButton > button, div.stDownloadButton > button { width: 100%; border: none;
  border-radius: 14px; padding: .8rem 1rem; font-size: 1.05rem; font-weight: 700; color: #fff;
  background: linear-gradient(135deg,#0077b6,#00b4d8); box-shadow: 0 8px 20px rgba(0,119,182,.35);
  transition: transform .2s, box-shadow .2s; }
div.stButton > button:hover, div.stDownloadButton > button:hover { transform: translateY(-3px);
  box-shadow: 0 14px 26px rgba(0,119,182,.45); color:#fff; }
button[data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
/* ===== Dark Mode fix: บังคับตัวอักษรนอกกล่อง input ในพื้นที่หลักให้เป็นสีเข้มเสมอ ===== */
:is([data-testid="stMain"], .main) :is(h1, h2, h3, h4, h5, h6, p, li, label, strong, em, span,
    [data-testid="stCaptionContainer"]):not(
    .hero *, .kcard *, .hl-pos *, .hl-warn *, button *,
    [data-testid="stAlert"] *, [data-baseweb="select"] *, [data-baseweb="input"] *,
    [data-baseweb="base-input"] *, [data-baseweb="textarea"] *,
    [data-testid="stFileUploader"] *, [data-testid="stDataFrame"] *,
    [data-testid="stDataEditor"] *, [data-baseweb="popover"] *) {
  color: #0b2545 !important;
}
:is([data-testid="stMain"], .main) :is([data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div) { color: #0b2545 !important; }
:is([data-testid="stMain"], .main) :is([data-testid="stTickBarMin"], [data-testid="stTickBarMax"],
    [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"]) { color: #1e3a5f !important; }

/* ชื่อแท็บ: ยังไม่เลือก = น้ำเงินเข้ม, เลือกอยู่ = ฟ้าเข้มตัวหนา */
button[data-baseweb="tab"], button[data-baseweb="tab"] p, button[data-baseweb="tab"] span {
  color: #1e3a5f !important; }
button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] span {
  color: #0077b6 !important; font-weight: 700 !important; }
div[data-baseweb="tab-border"] { background-color: rgba(11,37,69,.15) !important; }

/* ===== Mobile Responsive ===== */
@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: .8rem; padding-bottom: 2rem; }
  .hero { padding: 28px 20px; border-radius: 16px; margin-bottom: 16px;
    background-position: 72% center; position: relative; }
  .hero::before { content: ""; position: absolute; inset: 0; border-radius: inherit;
    background: rgba(6,24,54,.45); }
  .hero > * { position: relative; z-index: 1; }
  .hero h1 { font-size: clamp(1.45rem, 5.5vw, 2.4rem); }
  .hero p { font-size: clamp(0.9rem, 3.5vw, 1.05rem); max-width: 100%; margin-bottom: 12px; }
  .badge { padding: 4px 10px; font-size: 0.75rem; margin: 0 6px 6px 0; }
  .kcard { min-height: auto; padding: 18px 16px; margin-bottom: 10px; border-radius: 16px; }
  .kcard .t { font-size: .88rem; }
  .kcard .v { font-size: clamp(1.35rem, 5vw, 1.75rem); }
  div.stButton > button, div.stDownloadButton > button { font-size: 1rem; padding: .7rem .8rem; }
  button[data-baseweb="tab"] { font-size: .9rem; padding: .6rem .75rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), BANNER_FILE)) \
        or os.path.exists(BANNER_FILE):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), BANNER_FILE)
    p = p if os.path.exists(p) else BANNER_FILE
    banner_src = "data:image/jpeg;base64," + img_to_base64(p)
else:
    banner_src = BANNER_FALLBACK_URL

hero_html = (
    '<div class="hero" style="background-image: '
    'linear-gradient(90deg, rgba(6,24,54,.92) 0%, rgba(6,24,54,.72) 45%, rgba(6,24,54,.05) 100%), '
    f'url(\'{banner_src}\'), linear-gradient(135deg,#0b2545,#0077b6);">'
    '<h1>🚤 VelocityHull AI • Speedboat Valuation</h1>'
    '<p>ระบบประเมินราคาเรือสปีดโบ๊ทมือสองด้วย Machine Learning แบบ Stacking Ensemble '
    'แม่นยำ รวดเร็ว พร้อมช่วงราคาต่อรองสำหรับผู้ซื้อและผู้ขาย</p>'
    '<span class="badge">🧠 Stacking Ensemble</span>'
    '<span class="badge">🎯 R² 0.9851</span>'
    '<span class="badge">⚡ Real-time What-If</span>'
    '<span class="badge">📂 Batch Prediction</span>'
    '</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# โหลดโมเดล
# ----------------------------------------------------------------------------
model = load_model()
if model is None:
    st.error(f"❌ ไม่พบไฟล์โมเดล `{MODEL_FILE}` กรุณาวางไว้โฟลเดอร์เดียวกับ app_4.py")
    st.stop()

detected = _detect_categories(model)


def cats_for(col):
    return list(detected.get(col) or DEFAULT_CATS.get(col, []))


def build_brand_models():
    """เรียง A-Z และกรองให้เหลือเฉพาะ brand/model ที่ encoder ของโมเดลรู้จัก (ถ้าดึงได้)"""
    bm = {b: sorted(set(ms), key=str.lower)
          for b, ms in sorted(BRAND_MODELS_RAW.items(), key=lambda kv: kv[0].lower())}
    det_m, det_b = detected.get("model"), detected.get("brand")
    if det_m:
        f = {b: [m for m in ms if m in det_m] for b, ms in bm.items()}
        f = {b: ms for b, ms in f.items() if ms}
        bm = f or bm
    if det_b:
        f = {b: ms for b, ms in bm.items() if b in det_b}
        bm = f or bm
    return bm


BRAND_MODELS = build_brand_models()


def _match(value, options):
    """คืนค่าใน options ที่ตรงกับ value (ไม่สนตัวพิมพ์เล็ก/ใหญ่) ถ้าไม่มีคืน None"""
    for o in options:
        if str(o).lower() == str(value).lower():
            return o
    return None


def on_brand_change():
    """เปลี่ยนแบรนด์ -> รีเซ็ตรุ่นเป็นรุ่นแรกของแบรนด์นั้น"""
    ms = BRAND_MODELS.get(st.session_state.get("f_brand"), [])
    if ms:
        st.session_state["f_model"] = ms[0]


def build_engine_map():
    """engine_brand -> [engine_type ที่เลือกได้] (เรียง A-Z)
    ใช้คู่ที่พบจริงในชุดข้อมูล และจับคู่ชื่อกับ encoder ของโมเดลแบบไม่สนตัวพิมพ์เล็ก/ใหญ่
    ยี่ห้อที่ไม่มีในชุดข้อมูล -> แสดงประเภทเครื่องยนต์ทั้งหมด (fallback)"""
    all_types = list(detected.get("engine_type") or
                     sorted({t for ts in ENGINE_TYPES_RAW.values() for t in ts}))
    det_b = detected.get("engine_brand")
    brands = list(det_b) if det_b else list(ENGINE_TYPES_RAW.keys())
    em = {}
    for b in sorted(brands, key=str.lower):
        key = _match(b, ENGINE_TYPES_RAW.keys())
        ts = []
        if key:
            ts = [_match(t, all_types) for t in ENGINE_TYPES_RAW[key]]
            ts = [t for t in ts if t]
        em[b] = sorted(ts or all_types, key=str.lower)
    return em


ENGINE_MAP = build_engine_map()


def on_engbrand_change():
    """เปลี่ยนยี่ห้อเครื่องยนต์ -> รีเซ็ตประเภทเป็นตัวเลือกแรกที่กรองได้"""
    ts = ENGINE_MAP.get(st.session_state.get("f_engbrand"), [])
    if ts:
        st.session_state["f_engtype"] = ts[0]


# ----------------------------------------------------------------------------
# Session state เริ่มต้น
# ----------------------------------------------------------------------------
def _first(col, default):
    opts = detected.get(col)
    if opts and default not in opts:
        return opts[0]
    return default


INIT = dict(
    f_brand=_first("brand", "Sea Ray"), f_model=_first("model", "SPX 210"),
    f_year=2018, f_length=21.0, f_beam=8.5,
    f_hull=_first("hull_material", "Fiberglass"),
    f_engtype=_first("engine_type", "Sterndrive"),
    f_engbrand=_first("engine_brand", "MerCruiser"),
    f_nengines=1, f_hp=250, f_hours=300,
    f_fuel=_first("fuel_type", "Gasoline"),
    f_cond=8.0, f_maint=True, f_trailer=True, f_gps=True,
)
for k, v in INIT.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)


def apply_preset():
    name = st.session_state.get("preset_sel")
    if name in PRESETS:
        for k, v in PRESETS[name].items():
            st.session_state[k] = v


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ ตัวช่วยเดโมด่วน")
    st.selectbox("เลือกตัวอย่างเรือทดสอบ", ["— เลือกตัวอย่าง —"] + list(PRESETS.keys()),
                 key="preset_sel", on_change=apply_preset)
    st.caption("เลือกแล้วฟอร์มจะถูกเติมค่าให้อัตโนมัติ")
    st.markdown("### 🧠 ข้อมูลโมเดลเบื้องหลัง")
    st.markdown(
        '<div class="sbox">'
        '<b>อัลกอริทึม:</b> Stacking Ensemble<br>'
        '<b>Base Models:</b> Linear, Ridge, Lasso, Gradient Boosting, Random Forest<br>'
        f'<b>ความแม่นยำ (Test R²):</b> {R2_TEST}<br>'
        f'<b>ความคลาดเคลื่อนเฉลี่ย (MAE):</b> ~{MAE_BAHT:,} บาท'
        '</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🚀 ประเมินราคา", "🧪 What-If Simulator", "📜 Saved History",
    "📊 เปรียบเทียบ 7 โมเดล", "📂 Batch Prediction"])


def cat_select(container, label, key, col):
    opts = cats_for(col)
    cur = st.session_state.get(key)
    if cur is not None and cur not in opts:
        m = _match(cur, opts)
        if m is not None:
            st.session_state[key] = m
        else:
            opts.append(cur)
    return container.selectbox(label, opts, key=key)


# ============================ TAB 1 =========================================
with tab1:
    st.markdown("#### 📝 กรอกสเปกเรือ")
    a, b, c = st.columns(3)
    brands = list(BRAND_MODELS.keys())
    st.session_state["f_brand"] = _match(st.session_state.get("f_brand"), brands) or brands[0]
    brand = a.selectbox("แบรนด์ (brand)", brands, key="f_brand", on_change=on_brand_change)
    models = BRAND_MODELS[brand]
    st.session_state["f_model"] = _match(st.session_state.get("f_model"), models) or models[0]
    model_name = b.selectbox("รุ่น (model)", models, key="f_model")
    year = c.number_input("ปีที่ผลิต (year)", 1980, 2026, step=1, key="f_year")

    a, b, c = st.columns(3)
    length_ft = a.number_input("ความยาว (ft)", 8.0, 120.0, step=0.5, key="f_length")
    beam_ft = b.number_input("ความกว้าง (ft)", 4.0, 30.0, step=0.1, key="f_beam")
    hull = cat_select(c, "วัสดุตัวเรือ (hull_material)", "f_hull", "hull_material")

    a, b, c = st.columns(3)
    ebrands = list(ENGINE_MAP.keys())
    st.session_state["f_engbrand"] = _match(st.session_state.get("f_engbrand"), ebrands) or ebrands[0]
    engine_brand = a.selectbox("ยี่ห้อเครื่องยนต์ (engine_brand)", ebrands,
                               key="f_engbrand", on_change=on_engbrand_change)
    etypes = ENGINE_MAP[engine_brand]
    st.session_state["f_engtype"] = _match(st.session_state.get("f_engtype"), etypes) or etypes[0]
    engine_type = b.selectbox("ประเภทเครื่องยนต์ (engine_type)", etypes, key="f_engtype")
    fuel = cat_select(c, "เชื้อเพลิง (fuel_type)", "f_fuel", "fuel_type")

    a, b, c = st.columns(3)
    n_eng = a.number_input("จำนวนเครื่องยนต์", 1, 6, step=1, key="f_nengines")
    hp = b.number_input("แรงม้ารวม (HP)", 5, 3000, step=5, key="f_hp")
    hours = c.number_input("ชั่วโมงเครื่อง (engine_hours)", 0, 20000, step=10, key="f_hours")

    cond = st.slider("คะแนนสภาพเรือ (condition_score)", 1.0, 10.0, step=0.5, key="f_cond")
    a, b, c = st.columns(3)
    maint = a.checkbox("🔧 มีประวัติซ่อมบำรุง", key="f_maint")
    trailer = b.checkbox("🚛 แถมเทรลเลอร์", key="f_trailer")
    gps = c.checkbox("📡 มี GPS", key="f_gps")

    boat_age = max(0, REF_YEAR - int(year))
    st.caption(f"boat_age คำนวณอัตโนมัติ = {REF_YEAR} − {int(year)} = **{boat_age} ปี**")

    current = dict(
        brand=brand, model=model_name, year=int(year), boat_age=boat_age,
        length_ft=float(length_ft), beam_ft=float(beam_ft), hull_material=hull,
        engine_type=engine_type, engine_brand=engine_brand,
        number_of_engines=int(n_eng), horsepower_total=float(hp),
        engine_hours=float(hours), fuel_type=fuel, condition_score=float(cond),
        maintenance_record=1 if maint else 0,
        trailer_included=1 if trailer else 0,
        gps_included=1 if gps else 0,
    )
    st.session_state["current_input"] = current

    st.write("")
    if st.button("🚀 คำนวณราคาประเมินทันที", key="btn_calc"):
        try:
            price = float(predict_rows(model, [current])[0])
            st.session_state["last_result"] = dict(
                input=dict(current), price=price,
                time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        except Exception as e:
            st.session_state["last_result"] = None
            st.error(f"คำนวณไม่สำเร็จ: {e}")

    res = st.session_state.get("last_result")
    if res:
        price = res["price"]
        low, high = max(0.0, price - MAE_BAHT), price + MAE_BAHT
        st.write("")
        k1, k2, k3 = st.columns(3)
        k1.markdown(
            '<div class="kcard c1"><div class="t">💰 ราคาประเมินกลาง (AI Estimate)</div>'
            f'<div class="v">{baht(price)} บาท</div>'
            '<div class="s">ราคาที่โมเดลทำนายจากสเปกที่กรอก</div></div>', unsafe_allow_html=True)
        k2.markdown(
            '<div class="kcard c2"><div class="t">🤝 ช่วงราคาต่อรองแนะนำ (±MAE)</div>'
            f'<div class="v">{low:,.0f} – {high:,.0f} บาท</div>'
            f'<div class="s">คำนวณจาก ±{MAE_BAHT:,} บาท</div></div>', unsafe_allow_html=True)
        hp_val = float(res["input"].get("horsepower_total", 0) or 0)
        per_hp = price / hp_val if hp_val > 0 else 0.0
        k3.markdown(
            '<div class="kcard c3"><div class="t">⚙️ ราคาเฉลี่ยต่อแรงม้า (Price / HP)</div>'
            f'<div class="v">{per_hp:,.0f} บาท / แรงม้า</div>'
            '<div class="s">ความคุ้มค่าต่อกำลังเครื่องยนต์</div></div>', unsafe_allow_html=True)

        st.write("")
        g1, g2 = st.columns([1, 1])
        with g1:
            st.markdown("#### ✨ จุดเด่น-จุดสังเกตของเรือลำนี้")
            pos, warn = analyze(res["input"])
            html = "".join(f'<div class="hl-pos">✅ {t}</div>' for t in pos)
            html += "".join(f'<div class="hl-warn">⚠️ {t}</div>' for t in warn)
            st.markdown(html or "ไม่พบข้อสังเกตเด่นชัด", unsafe_allow_html=True)
        with g2:
            st.markdown("#### 📈 ช่วงราคาประเมิน")
            rng = pd.DataFrame({"ระดับ": ["ต่ำสุด", "ราคากลาง", "สูงสุด"],
                                "ราคา (บาท)": [low, price, high]})
            ch = alt.Chart(rng).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
                x=alt.X("ระดับ:N", sort=["ต่ำสุด", "ราคากลาง", "สูงสุด"], title=None),
                y=alt.Y("ราคา (บาท):Q"),
                color=alt.Color("ระดับ:N", legend=None, scale=alt.Scale(
                    domain=["ต่ำสุด", "ราคากลาง", "สูงสุด"],
                    range=["#fcbf49", "#0077b6", "#52b788"])),
                tooltip=["ระดับ", alt.Tooltip("ราคา (บาท):Q", format=",.2f")],
            ).properties(height=280)
            show_chart(ch)

        if st.button("💾 บันทึกผลนี้ลง Saved History", key="btn_save"):
            i = res["input"]
            st.session_state["history"].append({
                "เวลา": res["time"], "brand": i["brand"], "model": i["model"],
                "year": i["year"], "length_ft": i["length_ft"],
                "horsepower_total": i["horsepower_total"],
                "engine_hours": i["engine_hours"],
                "condition_score": i["condition_score"],
                "ราคาประเมิน": round(res["price"], 2),
                "ต่ำสุด": round(max(0.0, res["price"] - MAE_BAHT), 2),
                "สูงสุด": round(res["price"] + MAE_BAHT, 2),
            })
            st.success("บันทึกแล้ว! ดูได้ที่แท็บ Saved History")

# ============================ TAB 2 =========================================
WF = dict(w_year="year", w_hp="horsepower_total", w_hours="engine_hours",
          w_cond="condition_score", w_maint="maintenance_record",
          w_trailer="trailer_included", w_gps="gps_included")


def reset_whatif():
    cur = st.session_state["current_input"]
    st.session_state["w_year"] = int(cur["year"])
    st.session_state["w_hp"] = int(cur["horsepower_total"])
    st.session_state["w_hours"] = int(cur["engine_hours"])
    st.session_state["w_cond"] = float(cur["condition_score"])
    st.session_state["w_maint"] = bool(cur["maintenance_record"])
    st.session_state["w_trailer"] = bool(cur["trailer_included"])
    st.session_state["w_gps"] = bool(cur["gps_included"])


with tab2:
    st.markdown("#### 🧪 จำลองการปรับสเปก/ออปชัน ดูราคาเปลี่ยนแบบเรียลไทม์")
    st.caption("เริ่มจากสเปกในแท็บ 'ประเมินราคา' แล้วลองปรับค่าด้านล่าง")
    if "w_year" not in st.session_state:
        reset_whatif()
    st.button("🔄 รีเซ็ตให้ตรงกับฟอร์มหลัก", key="btn_wf_reset", on_click=reset_whatif)

    a, b = st.columns(2)
    w_year = a.slider("ปีที่ผลิต", 1980, 2026, key="w_year")
    w_hp = b.slider("แรงม้ารวม (HP)", 5, 1500, step=5, key="w_hp")
    a, b = st.columns(2)
    w_hours = a.slider("ชั่วโมงเครื่อง", 0, 3000, step=10, key="w_hours")
    w_cond = b.slider("คะแนนสภาพ", 1.0, 10.0, step=0.5, key="w_cond")
    a, b, c = st.columns(3)
    w_m = a.checkbox("🔧 ประวัติซ่อมบำรุง", key="w_maint")
    w_t = b.checkbox("🚛 เทรลเลอร์", key="w_trailer")
    w_g = c.checkbox("📡 GPS", key="w_gps")

    base = dict(st.session_state["current_input"])
    scen = dict(base)
    scen.update(year=int(w_year), boat_age=max(0, REF_YEAR - int(w_year)),
                horsepower_total=float(w_hp), engine_hours=float(w_hours),
                condition_score=float(w_cond), maintenance_record=int(w_m),
                trailer_included=int(w_t), gps_included=int(w_g))
    try:
        pb, ps = predict_rows(model, [base, scen])
        delta = ps - pb
        m1, m2, m3 = st.columns(3)
        m1.metric("ราคาตามฟอร์มหลัก", f"{pb:,.0f} บาท")
        m2.metric("ราคาหลังปรับสเปก", f"{ps:,.0f} บาท", f"{delta:+,.0f} บาท")
        m3.metric("เปลี่ยนแปลง", f"{(delta / pb * 100) if pb else 0:+.2f} %")

        cmp_df = pd.DataFrame({"สถานการณ์": ["ฟอร์มหลัก", "หลังปรับ"], "ราคา": [pb, ps]})
        ch = alt.Chart(cmp_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("สถานการณ์:N", title=None, sort=["ฟอร์มหลัก", "หลังปรับ"]),
            y=alt.Y("ราคา:Q", title="บาท"),
            color=alt.Color("สถานการณ์:N", legend=None,
                            scale=alt.Scale(range=["#90a4ae", "#00b4d8"])),
            tooltip=["สถานการณ์", alt.Tooltip("ราคา:Q", format=",.0f")],
        ).properties(height=260)

        hrs = np.linspace(0, 2000, 21)
        rows = []
        for hh in hrs:
            r = dict(scen)
            r["engine_hours"] = float(hh)
            rows.append(r)
        curve = pd.DataFrame({"ชั่วโมงเครื่อง": hrs, "ราคา": predict_rows(model, rows)})
        ln = alt.Chart(curve).mark_line(point=True, color="#0077b6", strokeWidth=3).encode(
            x="ชั่วโมงเครื่อง:Q", y=alt.Y("ราคา:Q", title="บาท"),
            tooltip=["ชั่วโมงเครื่อง", alt.Tooltip("ราคา:Q", format=",.0f")],
        ).properties(height=260)

        g1, g2 = st.columns(2)
        with g1:
            show_chart(ch)
        with g2:
            st.markdown("**ราคาเปลี่ยนตามชั่วโมงเครื่อง (สเปกที่ปรับแล้ว)**")
            show_chart(ln)
    except Exception as e:
        st.error(f"จำลองไม่สำเร็จ: {e}")

# ============================ TAB 3 =========================================
with tab3:
    st.markdown("#### 📜 ประวัติการประเมิน (เปรียบเทียบเรือหลายลำ)")
    hist = st.session_state["history"]
    if not hist:
        st.info("ยังไม่มีข้อมูล – ประเมินราคาแล้วกด '💾 บันทึกผลนี้' ในแท็บแรก")
    else:
        hdf = pd.DataFrame(hist)
        st.dataframe(hdf, hide_index=True)
        hdf["ชื่อเรือ"] = hdf["brand"].astype(str) + " " + hdf["model"].astype(str) \
            + " #" + (hdf.index + 1).astype(str)
        ch = alt.Chart(hdf).mark_bar(cornerRadiusTopRight=8, cornerRadiusBottomRight=8,
                                     color="#00b4d8").encode(
            y=alt.Y("ชื่อเรือ:N", sort="-x", title=None),
            x=alt.X("ราคาประเมิน:Q", title="บาท"),
            tooltip=["ชื่อเรือ", alt.Tooltip("ราคาประเมิน:Q", format=",.2f")],
        ).properties(height=max(200, 45 * len(hdf)))
        show_chart(ch)
        a, b = st.columns(2)
        a.download_button("⬇️ ดาวน์โหลดประวัติ (CSV)",
                          hdf.drop(columns=["ชื่อเรือ"]).to_csv(index=False).encode("utf-8-sig"),
                          "saved_history.csv", "text/csv")
        if b.button("🗑️ ล้างประวัติ", key="btn_clear"):
            st.session_state["history"] = []
            st.rerun()

# ============================ TAB 4 =========================================
with tab4:
    st.markdown("#### 📊 เปรียบเทียบประสิทธิภาพ 7 โมเดล")
    st.info("ผลทดสอบจริงบน Test set (แบ่งข้อมูล 80/20, random_state=42) จากการเทรนใน Colab "
            "เรียงตาม Test R² จากมากไปน้อย Lasso สูงสุดเพียงเล็กน้อย (ต่างจาก Stacking 0.0001) "
            "แอปนี้ใช้ Stacking Ensemble เป็นโมเดลหลักในการทำนายราคา "
            "ส่วน Random Forest ได้ค่า R² ต่ำสุดและ MAE สูงสุดในกลุ่ม")
    res_df = pd.DataFrame(MODEL_RESULTS, columns=["Model", "Test R²", "MAE (บาท)"]) \
        .sort_values("Test R²", ascending=False).reset_index(drop=True)
    order = res_df["Model"].tolist()
    show_df = pd.DataFrame({
        "อันดับ": range(1, len(res_df) + 1),
        "Model": res_df["Model"],
        "Test R²": res_df["Test R²"].map(lambda v: f"{v:.4f}"),
        "MAE (บาท)": res_df["MAE (บาท)"].map(lambda v: f"{v:,.2f}"),
    })
    st.dataframe(show_df, hide_index=True)
    bar_color = alt.condition(alt.datum.Model == MAIN_MODEL_NAME,
                              alt.value("#0077b6"), alt.value("#90a4ae"))
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Test R² (ยิ่งสูงยิ่งดี)**")
        show_chart(alt.Chart(res_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("Model:N", sort=order, title=None, axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("Test R²:Q", scale=alt.Scale(domain=[0.8, 1.0])),
            color=bar_color,
            tooltip=["Model", alt.Tooltip("Test R²:Q", format=".4f")]).properties(height=320))
    with g2:
        st.markdown("**MAE (ยิ่งต่ำยิ่งดี)**")
        show_chart(alt.Chart(res_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
            x=alt.X("Model:N", sort=order, title=None, axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("MAE (บาท):Q"),
            color=bar_color,
            tooltip=["Model", alt.Tooltip("MAE (บาท):Q", format=",.2f")]).properties(height=320))
    st.caption("แท่งสีน้ำเงินคือ Stacking Ensemble (โมเดลที่ใช้ในแอป)")

# ============================ TAB 5 =========================================
with tab5:
    st.markdown("#### 📂 ทำนายราคาเรือหลายลำพร้อมกัน (Batch Prediction)")
    st.caption("ไฟล์ต้องมีคอลัมน์: " + ", ".join(FEATURES) +
               " (boat_age เว้นว่างได้ ระบบคำนวณจาก year ให้) | maintenance_record, trailer_included, "
               "gps_included ใส่ Yes/No หรือ 1/0 ได้")
    tpl = pd.DataFrame([{**{k: v for k, v in dict(
        brand="Sea Ray", model="SPX 210", year=2018, boat_age=REF_YEAR - 2018,
        length_ft=21, beam_ft=8.5, hull_material="Fiberglass", engine_type="Sterndrive",
        engine_brand="MerCruiser", number_of_engines=1, horsepower_total=250,
        engine_hours=300, fuel_type="Gasoline", condition_score=8,
        maintenance_record="Yes", trailer_included="Yes", gps_included="Yes").items()}}])
    st.download_button("⬇️ ดาวน์โหลดไฟล์ตัวอย่าง (CSV)",
                       tpl.to_csv(index=False).encode("utf-8-sig"), "batch_template.csv", "text/csv")
    up = st.file_uploader("อัปโหลดไฟล์ CSV หรือ Excel", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            if up.name.lower().endswith(".csv"):
                raw = pd.read_csv(up)
            else:
                raw = pd.read_excel(up)  # ต้องมี openpyxl สำหรับ .xlsx
            raw.columns = [str(c).strip() for c in raw.columns]
            if "boat_age" not in raw.columns and "year" in raw.columns:
                raw["boat_age"] = (REF_YEAR - raw["year"]).clip(lower=0)
            missing = [c for c in FEATURES if c not in raw.columns]
            if missing:
                st.error("คอลัมน์ไม่ครบ: " + ", ".join(missing))
            else:
                work = raw.copy()
                for col in BIN_COLS:
                    work[col] = work[col].apply(to_bin)
                preds = predict_rows(model, work.to_dict("records"))
                out = raw.copy()
                out["predicted_price"] = np.round(preds, 2)
                out["price_low"] = np.round(np.clip(preds - MAE_BAHT, 0, None), 2)
                out["price_high"] = np.round(preds + MAE_BAHT, 2)
                st.success(f"ทำนายสำเร็จ {len(out):,} ลำ")
                m1, m2, m3 = st.columns(3)
                m1.metric("ราคาเฉลี่ย", f"{preds.mean():,.0f} บาท")
                m2.metric("ต่ำสุด", f"{preds.min():,.0f} บาท")
                m3.metric("สูงสุด", f"{preds.max():,.0f} บาท")
                st.dataframe(out, hide_index=True)
                st.download_button("⬇️ ดาวน์โหลดผลลัพธ์ (CSV)",
                                   out.to_csv(index=False).encode("utf-8-sig"),
                                   "batch_predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"อ่านไฟล์/ทำนายไม่สำเร็จ: {e}")

st.markdown("<br><center style='color:#6b7c93;font-size:.85rem'>"
            "🚤 VelocityHull AI • Speedboat Valuation • Stacking Ensemble • สร้างด้วย Streamlit</center>",
            unsafe_allow_html=True)
