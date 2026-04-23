import streamlit as st
import pandas as pd
import joblib

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Placement Prediction", layout="wide")

# =========================
# LOAD MODEL
# =========================
model_cls = joblib.load("models/best_cls.pkl")
model_reg = joblib.load("models/best_reg.pkl")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/processed/clean_data.csv")

# 🔥 DROP YANG GAK DIPAKE MODEL
X = df.drop(['placement_status', 'salary_lpa', 'Student_ID'], axis=1)

# =========================
# HEADER
# =========================
st.markdown("""
# 🎓 Student Placement & Salary Prediction
### Prediksi peluang kerja & estimasi gaji mahasiswa
""")

st.markdown("---")

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("📥 Input Student Data")

input_dict = {}

for col in X.columns:
    if X[col].dtype == "object":
        input_dict[col] = st.sidebar.selectbox(col, X[col].unique())
    else:
        input_dict[col] = st.sidebar.slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].mean())
        )

input_data = pd.DataFrame([input_dict])

# =========================
# LAYOUT
# =========================
col1, col2 = st.columns([1, 1])

# =========================
# INPUT SUMMARY (🔥 CARD STYLE)
# =========================
with col1:
    st.subheader("📊 Input Summary")

    cols = st.columns(3)

    for i, col_name in enumerate(input_data.columns):
        value = input_data[col_name].values[0]

        # format angka biar rapi
        if isinstance(value, float):
            value = round(value, 2)

        with cols[i % 3]:
            st.markdown(f"""
            <div style="
                background-color:#111827;
                padding:15px;
                border-radius:10px;
                margin-bottom:10px;
                border:1px solid #374151;
            ">
                <div style="color:#9CA3AF; font-size:12px;">{col_name}</div>
                <div style="color:white; font-size:18px; font-weight:bold;">{value}</div>
            </div>
            """, unsafe_allow_html=True)

# =========================
# PREDICTION PANEL
# =========================
with col2:

    st.subheader("🎯 Prediction Panel")

    if st.button("🚀 Run Prediction"):

        pred_cls = model_cls.predict(input_data)[0]
        pred_reg = model_reg.predict(input_data)[0]

        c1, c2 = st.columns(2)

        c1.metric("Placement Status", pred_cls)
        c2.metric("Salary (LPA)", f"{pred_reg:.2f}")

        # =========================
        # PROBABILITY
        # =========================
        try:
            proba = model_cls.predict_proba(input_data)[0]

            df_proba = pd.DataFrame({
                "Class": model_cls.classes_,
                "Probability": proba
            })

            st.subheader("📊 Placement Probability")
            st.bar_chart(df_proba.set_index("Class"))

            confidence = max(proba)

            if confidence > 0.8:
                st.success(f"🔥 High Confidence ({confidence:.2f})")
            elif confidence > 0.6:
                st.warning(f"⚠️ Medium Confidence ({confidence:.2f})")
            else:
                st.error(f"❌ Low Confidence ({confidence:.2f})")

        except:
            st.info("Model tidak support probability")

        # =========================
        # INSIGHT
        # =========================
        st.subheader("🧠 Insight")

        if pred_cls == "Placed":
            st.success("Mahasiswa ini kemungkinan BESAR akan mendapatkan pekerjaan.")
        else:
            st.error("Mahasiswa ini kemungkinan BELUM mendapatkan pekerjaan.")

        if pred_reg > df['salary_lpa'].mean():
            st.info("💰 Gaji di atas rata-rata.")
        else:
            st.info("💰 Gaji di bawah rata-rata.")

# =========================
# SALARY COMPARISON
# =========================
st.markdown("---")

if "pred_reg" in locals():

    avg_salary = df['salary_lpa'].mean()
    max_salary = df['salary_lpa'].max()

    df_salary = pd.DataFrame({
        "Category": ["Predicted", "Average", "Max"],
        "Salary": [pred_reg, avg_salary, max_salary]
    })

    st.subheader("💰 Salary Comparison")
    st.bar_chart(df_salary.set_index("Category"))

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("🚀 ML Deployment Project | Streamlit App")