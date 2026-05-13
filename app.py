# app.py
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt
def to_scalar(x):
    return float(np.asarray(x).ravel()[0])
# ========== 页面配置 ==========
st.set_page_config(page_title="Hearing Loss Risk Prediction", layout="wide")

st.title("Hearing Loss Risk Prediction")
st.caption("Machine learning modeling vs. traditional regression modeling based on 5 predictors")


# ========== 1️⃣ Sidebar Inputs ==========
st.sidebar.header("Enter individual data")

# 🔹 修正版：纯数字映射
screening_label_map = {
    "Unilateral referral": 1,
    "Bilateral referral": 2
}
screening_str = st.sidebar.selectbox(
    "Screening result",
    options=list(screening_label_map.keys()),
    index=0,
    help="Select screening outcome"
)
screening = screening_label_map[screening_str]

# ---- Craniofacial anomalies ----
cranio_label_map = {
    "No": 0,
    "Yes": 1
}
cranio_str = st.sidebar.selectbox(
    "Craniofacial anomalies",
    options=list(cranio_label_map.keys()),
    index=0,
    help="Select whether craniofacial anomalies are present"
)
craniofacial = cranio_label_map[cranio_str]

birth_length = st.sidebar.number_input("Birth length (cm)", min_value=0.0, max_value=100.0, value=50.0)
apgar1 = st.sidebar.number_input("1-minute Apgar score", min_value=0, max_value=10, value=10)
age = st.sidebar.number_input("Age at first diagnosis visit (months)", min_value=0.0, max_value=72.0, value=3.0)

# 构建输入数据（全部数值化）
X_input = pd.DataFrame(
    [[float(screening), float(int(craniofacial)), float(birth_length), float(apgar1), float(age)]],
    columns=["Screening result", "Craniofacial anomalies", "Birth length", "1-minute Apgar score", "Age"]
)
st.subheader("Input individual data preview")

# 去掉索引、保留整洁格式
X_input_display = X_input.reset_index(drop=True)
X_input_display = X_input_display.round(2)  # 去除 0.000000

st.dataframe(X_input_display, use_container_width=True, hide_index=True)

# ========== 2️⃣ 载入模型 ==========
@st.cache_resource(show_spinner=False)
def load_xgb_model(path="xgb_hearing_model.pkl"):
    model_obj = joblib.load(path)
    if isinstance(model_obj, dict):
        return list(model_obj.values())[0]
    return model_obj

try:
    model_xgb = load_xgb_model()
except Exception as e:
    st.error(f"⚠️ Could not load model file: {e}")
    st.stop()


# ========== 3️⃣ Logistic 模型（R 系数）==========
LR_COEF = {
    "Intercept":             -8.6135,
    "Screening result":       0.7734,
    "Craniofacial anomalies": 3.2080,
    "Birth length":           0.0821,
    "1-minute Apgar score":   0.3146,
    "Age":                    0.0833
}

def predict_lr_proba(df):
    """用 R 系数计算逻辑回归概率"""
    z = LR_COEF["Intercept"]
    for col in df.columns:
        z += LR_COEF[col] * float(df[col].values[0])
    return float(1 / (1 + np.exp(-z)))


# ========== 4️⃣ 可视化预测条 ==========
def render_gauge(label, p):
    """
    eClinicalMedicine 风格的统一风险渐变条
    渐变方向：蓝 → 橙 → 粉
    小三角倒置 + 标签在上方
    """
    p = max(0, min(1, float(p)))
    pct = p * 100
    left = f"{pct:.1f}%"

    # === 单条三色渐变 ===
    gradient = "linear-gradient(90deg, #00B8FF 0%, #FFA500 50%, #FF5C8A 100%)"

    # === HTML结构 ===
    html_code = f"""
    <div style="margin: 18px 0;">
        <div style="font-weight: 600; font-size: 16px; margin-bottom: 6px; color:#222;">
            {label}
        </div>
        <div style="
            position: relative; height: 28px; border-radius: 14px;
            background: {gradient};
            box-shadow: inset 0 0 8px rgba(0,0,0,0.25);
        ">
            <!-- 标签在上方 -->
            <div style="position: absolute; bottom: 34px; left: {pct}%; transform: translateX(-50%);
                        color: #222; font-size: 12px; text-align: center;">
                <span style="background: #fff; padding: 3px 6px; border-radius: 4px;
                             box-shadow: 0 0 4px rgba(0,0,0,0.25); white-space: nowrap;">
                    Predicted risk = {pct:.1f}%
                </span><br>▼
            </div>
        </div>
    </div>
    """
    st.markdown(html_code, unsafe_allow_html=True)


# ========== 5️⃣ 执行预测 ==========
if st.button("Predict"):
    try:
        # XGBoost 预测
        proba_xgb = to_scalar(model_xgb.predict_proba(X_input)[:, 1])
        pct_xgb = proba_xgb * 100
        st.success(f"Machine learning model (XGBoost) predicted probability of hearing loss: **{pct_xgb:.1f}%**")

        # Logistic 模型预测
        proba_lr = to_scalar(predict_lr_proba(X_input))
        pct_lr = proba_lr * 100
        st.success(f"Traditional logistic regression model predicted probability of hearing loss: **{pct_lr:.1f}%**")

        # 分隔线与图形展示
        st.write("---")
        st.subheader("Visualization of predicted hearing loss risk")
        render_gauge("Machine learning model (XGBoost)", proba_xgb)
        render_gauge("Traditional logistic regression model", proba_lr)

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")

