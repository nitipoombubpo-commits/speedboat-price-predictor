import base64
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Speedboat AI Valuation Pro",
    page_icon="🚤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# อ้างอิงโฟลเดอร์ที่ไฟล์ .py นี้ตั้งอยู่เสมอ (ปลอดภัยทั้งรันในเครื่องและอัปโหลดขึ้นเว็บ)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "speedboat_stacking_model.joblib"
BANNER_PATH = BASE_DIR / "banner.jpg"


# ฟังก์ชันโหลดรูปพื้นหลังแบนเนอร์ (รองรับทั้งไฟล์ในเครื่อง banner.jpg และลิงก์สำรอง)
def get_banner_bg_css():
    if BANNER_PATH.exists():
        encoded = base64.b64encode(BANNER_PATH.read_bytes()).decode()
        img_url = f"data:image/jpeg;base64,{encoded}"
    else:
        img_url = "https://images.unsplash.com/photo-1567899378494-47b22a2ae96a?auto=format&fit=crop&w=1600&q=80"

    return f"""
    <style>
    .hero-banner {{
        background-image: linear-gradient(90deg, rgba(8, 28, 44, 0.92) 0%, rgba(15, 52, 78, 0.76) 60%, rgba(15, 52, 78, 0.42) 100%),
                          url("{img_url}");
        background-size: cover;
        background-position: center 55%;
        padding: clamp(1.4rem, 4vw, 2.6rem) clamp(1.2rem, 3.5vw, 2.4rem);
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.15);
    }}
    .hero-badge {{
        display: inline-block;
        background: rgba(0, 188, 212, 0.25);
        border: 1px solid #4dd0e1;
        color: #e0f7fa;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: clamp(0.72rem, 1.8vw, 0.85rem);
        font-weight: 600;
        margin-bottom: 0.6rem;
    }}
    .hero-banner h1 {{
        margin: 0;
        font-size: clamp(1.35rem, 3.5vw, 2.2rem);
        line-height: 1.25;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 0 2px 8px rgba(0,0,0,0.45);
    }}
    .hero-banner p {{
        margin: 0.5rem 0 0 0;
        color: #d9f1fa;
        font-size: clamp(0.88rem, 2vw, 1.05rem);
        line-height: 1.5;
        max-width: 720px;
    }}
    .price-card {{
        background: linear-gradient(135deg, #e0f7fa 0%, #b2ebf2 100%);
        border-left: 6px solid #00838f;
        padding: 1.1rem 1.35rem;
        border-radius: 12px;
        color: #004d40;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        margin-bottom: 0.75rem;
    }}
    .price-value {{
        font-size: clamp(1.3rem, 2.5vw, 1.8rem);
        font-weight: 800;
        margin-top: 4px;
        word-break: break-word;
    }}
    .range-card {{
        background: #f0f7ff;
        border-left: 6px solid #1565c0;
        padding: 1.1rem 1.35rem;
        border-radius: 12px;
        color: #0d47a1;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        margin-bottom: 0.75rem;
    }}
    .model-card {{
        background: #f6edfa;
        border-left: 6px solid #7b1fa2;
        padding: 1.1rem 1.35rem;
        border-radius: 12px;
        color: #4a148c;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        margin-bottom: 0.75rem;
    }}
    .sub-card-value {{
        font-size: clamp(1.05rem, 2vw, 1.35rem);
        font-weight: 700;
        margin-top: 8px;
        word-break: break-word;
    }}

    /* ปรับแต่งเพิ่มเติมเมื่อเปิดบนหน้าจอมือถือ */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 2.5rem !important;
        }}
        .hero-banner {{
            border-radius: 12px;
            margin-bottom: 1rem;
        }}
    }}
    </style>
    """


st.markdown(get_banner_bg_css(), unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# เก็บประวัติการประเมินใน Session State
if "history" not in st.session_state:
    st.session_state.history = []

PRESETS = {
    "Sea Ray SPX 210 (เรือครอบครัวขนาดกลาง)": {
        "brand": "Sea Ray",
        "model": "SPX 210",
        "year": 2021,
        "length_ft": 21.0,
        "beam_ft": 8.6,
        "hull_material": "fiberglass",
        "engine_type": "outboard",
        "engine_brand": "Yamaha",
        "number_of_engines": 1,
        "horsepower_total": 150,
        "engine_hours": 245,
        "fuel_type": "gasoline",
        "condition_score": 4,
        "maintenance_record": "Yes",
        "trailer_included": "Yes",
        "gps_included": "Yes",
    },
    "Cobalt R5 (เรือพรีเมียมสมรรถนะสูง)": {
        "brand": "Cobalt",
        "model": "R5",
        "year": 2022,
        "length_ft": 25.0,
        "beam_ft": 8.6,
        "hull_material": "fiberglass",
        "engine_type": "sterndrive",
        "engine_brand": "Volvo Penta",
        "number_of_engines": 1,
        "horsepower_total": 350,
        "engine_hours": 120,
        "fuel_type": "gasoline",
        "condition_score": 5,
        "maintenance_record": "Yes",
        "trailer_included": "Yes",
        "gps_included": "Yes",
    },
    "Quicksilver Activ 675 (รุ่นเริ่มต้นใช้งานทั่วไป)": {
        "brand": "Quicksilver",
        "model": "Activ 675",
        "year": 2016,
        "length_ft": 19.0,
        "beam_ft": 8.0,
        "hull_material": "fiberglass",
        "engine_type": "outboard",
        "engine_brand": "Mercury",
        "number_of_engines": 1,
        "horsepower_total": 115,
        "engine_hours": 850,
        "fuel_type": "gasoline",
        "condition_score": 3,
        "maintenance_record": "No",
        "trailer_included": "No",
        "gps_included": "No",
    },
}

# แถบด้านข้าง (Sidebar)
with st.sidebar:
    st.header("⚡ ตัวช่วยเดโมด่วน")
    selected_preset = st.selectbox("เลือกตัวอย่างเรือทดสอบ:", list(PRESETS.keys()))
    preset = PRESETS[selected_preset]

    st.divider()
    st.markdown("### 📊 ข้อมูลโมเดลเบื้องหลัง")
    st.info(
        "**อัลกอริทึม:** Stacking Ensemble\n\n"
        "**Base Models:** Linear, Ridge, Lasso, Gradient Boosting, Random Forest\n\n"
        "**ความแม่นยำ (Test R²):** 0.9851\n\n"
        "**ความคลาดเคลื่อนเฉลี่ย (MAE):** ~130,000 บาท"
    )
    st.caption("💡 ทิป: หากต้องการใช้รูปเรือของตัวเองเป็นแบนเนอร์ ให้นำรูปมาวางในโฟลเดอร์ speed แล้วตั้งชื่อว่า `banner.jpg`")

# แบนเนอร์ส่วนหัวพร้อมรูปเรือสปีดโบ๊ท
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">AI MARINE VALUATION SYSTEM</div>
        <h1>🚤 ระบบประเมินราคาเรือสปีดโบ๊ทมือสองอัจฉริยะ</h1>
        <p>วิเคราะห์และประเมินมูลค่าตลาดอย่างแม่นยำด้วยโมเดล Stacking Ensemble Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# แบ่งหน้าจอเป็น 4 แท็บ
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 ประเมินราคาเรือ",
        "⚖️ จำลองเทียบออปชัน (What-If)",
        "📈 ประสิทธิภาพโมเดล AI",
        "📂 ทำนายจากไฟล์ Excel",
    ]
)

# ================= TAB 1: ประเมินราคา =================
with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🛥️ ข้อมูลตัวเรือ")
        brand = st.text_input("ยี่ห้อเรือ (Brand)", value=preset["brand"])
        model_name = st.text_input("รุ่นเรือ (Model)", value=preset["model"])
        year = st.number_input("ปีที่ผลิต (Year)", min_value=1990, max_value=2026, value=preset["year"])
        boat_age = max(0, 2025 - year)
        st.caption(f"อายุเรือคำนวณอัตโนมัติ: **{boat_age} ปี**")
        length_ft = st.number_input("ความยาว / ฟุต (Length)", min_value=10.0, max_value=60.0, value=preset["length_ft"], step=0.5)
        beam_ft = st.number_input("ความกว้าง / ฟุต (Beam)", min_value=4.0, max_value=20.0, value=preset["beam_ft"], step=0.1)
        hull_options = ["fiberglass", "aluminum", "inflatable", "other"]
        hull_material = st.selectbox("วัสดุตัวเรือ (Hull)", hull_options, index=hull_options.index(preset["hull_material"]))

    with col2:
        st.markdown("#### ⚙️ ขุมพลังเครื่องยนต์")
        eng_type_options = ["outboard", "inboard", "sterndrive", "jet"]
        engine_type = st.selectbox("ประเภทเครื่องยนต์", eng_type_options, index=eng_type_options.index(preset["engine_type"]))
        engine_brand = st.text_input("ยี่ห้อเครื่องยนต์", value=preset["engine_brand"])
        number_of_engines = st.number_input("จำนวนเครื่องยนต์", min_value=1, max_value=4, value=preset["number_of_engines"])
        horsepower_total = st.slider("แรงม้ารวม (HP)", min_value=50, max_value=1000, value=preset["horsepower_total"], step=5)
        engine_hours = st.slider("ชั่วโมงใช้งานเครื่องยนต์ (ชม.)", min_value=0, max_value=2500, value=preset["engine_hours"], step=10)
        fuel_options = ["gasoline", "diesel", "electric"]
        fuel_type = st.selectbox("เชื้อเพลิง", fuel_options, index=fuel_options.index(preset["fuel_type"]))

    with col3:
        st.markdown("#### 🛠️ สภาพและอุปกรณ์เสริม")
        condition_score = st.slider("คะแนนสภาพเรือ (1 = ทรุดโทรม, 5 = ใหม่มาก)", min_value=1, max_value=5, value=preset["condition_score"])
        st.progress(condition_score / 5.0)
        maintenance_record = st.radio("มีประวัติการซ่อมบำรุง", ["Yes", "No"], index=0 if preset["maintenance_record"] == "Yes" else 1, horizontal=True)
        trailer_included = st.radio("แถมเทรลเลอร์ลากเรือ", ["Yes", "No"], index=0 if preset["trailer_included"] == "Yes" else 1, horizontal=True)
        gps_included = st.radio("แถมระบบนำทาง GPS", ["Yes", "No"], index=0 if preset["gps_included"] == "Yes" else 1, horizontal=True)

    st.divider()

    input_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "year": year,
        "boat_age": boat_age,
        "length_ft": length_ft,
        "beam_ft": beam_ft,
        "hull_material": hull_material,
        "engine_type": engine_type,
        "engine_brand": engine_brand,
        "number_of_engines": number_of_engines,
        "horsepower_total": horsepower_total,
        "engine_hours": engine_hours,
        "fuel_type": fuel_type,
        "condition_score": condition_score,
        "maintenance_record": 1 if maintenance_record == "Yes" else 0,
        "trailer_included": 1 if trailer_included == "Yes" else 0,
        "gps_included": 1 if gps_included == "Yes" else 0,
    }])

    btn_col1, btn_col2 = st.columns([3, 1])
    with btn_col1:
        calc_clicked = st.button("🚀 คำนวณราคาประเมินทันที", type="primary", use_container_width=True)
    with btn_col2:
        save_clicked = st.button("📌 บันทึกลงตารางเทียบ", use_container_width=True)

    pred_price = max(0.0, float(model.predict(input_df)[0]))

    if save_clicked:
        st.session_state.history.append({
            "ยี่ห้อ / รุ่น": f"{brand} {model_name}",
            "ปี": year,
            "ความยาว (ft)": length_ft,
            "แรงม้า (HP)": horsepower_total,
            "ชั่วโมงเครื่อง": engine_hours,
            "สภาพ (1-5)": condition_score,
            "ราคาประเมิน (บาท)": round(pred_price, 2),
        })
        st.toast("บันทึกข้อมูลเรือลงตารางเปรียบเทียบแล้ว!", icon="✅")

    if calc_clicked or save_clicked:
        mae_margin = 130000.0
        low_price = max(0.0, pred_price - mae_margin)
        high_price = pred_price + mae_margin

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="price-card">
                    <div style="font-size:0.9rem; font-weight:600;">💰 ราคาประเมินกลาง (AI Estimate)</div>
                    <div class="price-value">{pred_price:,.2f} บาท</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="range-card">
                    <div style="font-size:0.9rem; font-weight:600;">🤝 ช่วงราคาต่อรองแนะนำ (±MAE)</div>
                    <div class="sub-card-value">{low_price:,.0f} – {high_price:,.0f} บาท</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="model-card">
                    <div style="font-size:0.9rem; font-weight:600;">🎯 ความน่าเชื่อถือของโมเดล</div>
                    <div class="sub-card-value">R² = 0.9851 (Stacking)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        insights = []
        if engine_hours <= 300:
            insights.append("✨ **ชั่วโมงเครื่องยนต์ต่ำ** (ใช้งานน้อยกว่า 300 ชม. ช่วยรักษามูลค่าขายต่อได้ดี)")
        elif engine_hours >= 800:
            insights.append("⚠️ **ชั่วโมงเครื่องยนต์ค่อนข้างสูง** (ควรเผื่องบตรวจเช็กซ่อมบำรุงเครื่องยนต์)")

        if condition_score >= 4 and maintenance_record == "Yes":
            insights.append("🛡️ **ประวัติการดูแลดีเยี่ยม** (สภาพเรือ 4–5 คะแนน พร้อมประวัติซ่อมบำรุงครบ)")

        if trailer_included == "Yes" and gps_included == "Yes":
            insights.append("🎁 **ออปชันครบพร้อมออกทริป** (รวมทั้งเทรลเลอร์และระบบ GPS เพิ่มความคุ้มค่า)")

        if insights:
            st.markdown("#### 💡 บทวิเคราะห์จุดเด่นเบื้องต้น")
            for item in insights:
                st.write(item)

    if st.session_state.history:
        st.divider()
        h_col1, h_col2 = st.columns([4, 1])
        with h_col1:
            st.subheader("📋 ตารางเปรียบเทียบเรือที่บันทึกไว้")
        with h_col2:
            if st.button("🗑️ ล้างประวัติ"):
                st.session_state.history = []
                st.rerun()

        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

# ================= TAB 2: จำลองเปรียบเทียบ (What-If) =================
with tab2:
    st.subheader("⚖️ ทดลองปรับออปชันเพื่อดูผลกระทบต่อราคาเรือ")
    st.write("เปรียบเทียบราคาเรือลำปัจจุบันในแท็บแรก กับกรณีที่ปรับปรุงสภาพหรือเพิ่มอุปกรณ์เสริม")

    base_price = float(model.predict(input_df)[0])

    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        sim_hp = st.slider("จำลองเปลี่ยนแรงม้ารวม (HP)", 50, 1000, int(horsepower_total), step=10)
        sim_cond = st.slider("จำลองปรับสภาพเรือ (Condition Score)", 1, 5, int(condition_score))
    with sim_col2:
        sim_trailer = st.checkbox("แถมเทรลเลอร์ (Trailer)", value=(trailer_included == "Yes"))
        sim_gps = st.checkbox("แถม GPS", value=(gps_included == "Yes"))
        sim_maint = st.checkbox("มีประวัติซ่อมบำรุงครบ (Maintenance Record)", value=(maintenance_record == "Yes"))

    sim_df = input_df.copy()
    sim_df["horsepower_total"] = sim_hp
    sim_df["condition_score"] = sim_cond
    sim_df["trailer_included"] = 1 if sim_trailer else 0
    sim_df["gps_included"] = 1 if sim_gps else 0
    sim_df["maintenance_record"] = 1 if sim_maint else 0

    sim_price = float(model.predict(sim_df)[0])
    diff_price = sim_price - base_price

    m1, m2 = st.columns(2)
    m1.metric("ราคาสเปกเดิม (Baseline)", f"{base_price:,.2f} บาท")
    m2.metric(
        "ราคาหลังปรับสเปก (Simulated)",
        f"{sim_price:,.2f} บาท",
        delta=f"{diff_price:+,.2f} บาท",
    )

# ================= TAB 3: ประสิทธิภาพโมเดล =================
with tab3:
    st.subheader("📈 เปรียบเทียบประสิทธิภาพทั้ง 7 โมเดลจากชุดข้อมูลทดสอบ")
    perf_df = pd.DataFrame(
        {
            "Model": ["Lasso", "Stacking Ensemble", "Ridge", "Linear Regression", "Voting Ensemble", "Gradient Boosting", "Random Forest"],
            "Test R2": [0.9852, 0.9851, 0.9834, 0.9825, 0.9793, 0.9334, 0.8700],
            "Test MAE (Baht)": [128000, 130000, 132000, 145000, 149000, 253000, 350000],
        }
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("**ค่าความแม่นยำ Test R² (ยิ่งใกล้ 1.0 ยิ่งดี)**")
        st.bar_chart(perf_df.set_index("Model")["Test R2"], color="#00838f")
    with ch2:
        st.markdown("**ค่าความคลาดเคลื่อนเฉลี่ย Test MAE (ยิ่งต่ำยิ่งดี)**")
        st.bar_chart(perf_df.set_index("Model")["Test MAE (Baht)"], color="#ef6c00")

    st.dataframe(perf_df, use_container_width=True, hide_index=True)

# ================= TAB 4: ทำนายจากไฟล์ Excel/CSV =================
with tab4:
    st.subheader("📂 ประเมินราคาเรือจำนวนมากพร้อมกัน (Batch Prediction)")
    st.write("อัปโหลดไฟล์ `.csv` หรือ `.xlsx` ที่มีคอลัมน์สเปกเรือครบทั้ง 17 คอลัมน์ เพื่อให้โมเดลทำนายราคาทุกลำในครั้งเดียว")

    uploaded_file = st.file_uploader("เลือกไฟล์ข้อมูลเรือ (.csv หรือ .xlsx)", type=["csv", "xlsx"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                batch_df = pd.read_csv(uploaded_file)
            else:
                batch_df = pd.read_excel(uploaded_file)

            feature_cols = [
                "brand", "model", "year", "boat_age", "length_ft", "beam_ft",
                "hull_material", "engine_type", "engine_brand", "number_of_engines",
                "horsepower_total", "engine_hours", "fuel_type", "condition_score",
                "maintenance_record", "trailer_included", "gps_included",
            ]
            preds = model.predict(batch_df[feature_cols])
            result_df = batch_df.copy()
            result_df["predicted_asking_price"] = preds.round(2)

            st.success(f"ประเมินราคาสำเร็จทั้งหมด {len(result_df)} ลำ!")
            st.dataframe(result_df, use_container_width=True)

            csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ ดาวน์โหลดผลลัพธ์เป็นไฟล์ CSV",
                data=csv_bytes,
                file_name="speedboat_batch_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"ไม่สามารถประมวลผลไฟล์ได้ กรุณาตรวจสอบชื่อคอลัมน์ในไฟล์: {e}")