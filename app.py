import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# إعدادات الصفحة
st.set_page_config(
    page_title="فحص الطرق بالذكاء الاصطناعي | Road AI",
    page_icon="🛣️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# تنسيق CSS حديث مع دعم الاتجاه من اليمين إلى اليسار (RTL)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
    }

    .main .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 28px 26px;
        color: #f8fafc;
        box-shadow: 0 18px 40px rgba(2, 6, 23, 0.35);
        margin-bottom: 22px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(45, 212, 191, 0.16);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 8px 0;
        line-height: 1.3;
        color: #ffffff;
    }

    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.65;
    }

    .result-card {
        border-radius: 18px;
        padding: 22px 24px;
        margin-top: 14px;
        margin-bottom: 18px;
        border: 1px solid;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
    }

    .res-intact {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.16), rgba(6, 78, 59, 0.25));
        border-color: rgba(52, 211, 153, 0.45);
    }

    .res-damaged {
        background: linear-gradient(145deg, rgba(239, 68, 68, 0.18), rgba(127, 29, 29, 0.28));
        border-color: rgba(248, 113, 113, 0.5);
    }

    .res-notroad {
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.16), rgba(120, 53, 15, 0.25));
        border-color: rgba(251, 191, 36, 0.45);
    }

    .res-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
        margin-bottom: 10px;
    }

    .res-label {
        font-size: 1.3rem;
        font-weight: 800;
        color: #f8fafc;
    }

    .res-conf {
        background: rgba(15, 23, 42, 0.65);
        color: #f1f5f9;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        border: 1px solid rgba(255, 255, 255, 0.14);
    }

    .res-rec {
        font-size: 0.98rem;
        color: #e2e8f0;
        line-height: 1.65;
        margin: 0;
    }

    .prob-box {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 18px 20px;
        margin-top: 12px;
    }

    .prob-title {
        font-size: 1rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 12px;
    }

    div[data-testid="stFileUploader"] section {
        border-radius: 16px !important;
        border: 1.5px dashed rgba(94, 234, 212, 0.45) !important;
        background: rgba(15, 23, 42, 0.35) !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_road_model():
    return tf.keras.models.load_model("road_model.keras")

model = load_road_model()

# الترتيب الأبجدي المطابق لمجلدات التدريب:
# 0: 0_Intact | 1: 2_Damaged | 2: 3_Not_Road
CLASS_NAMES = [
    "شارع سليم (Intact Road)",
    "شارع تالف / حفر (Damaged Road)",
    "ليست صورة طريق (Not a Road)"
]

# بطاقة العنوان الرئيسية
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">MobileNetV2 • Deep Learning Computer Vision</div>
    <h1 class="hero-title">🛣️ النظام الذكي للكشف عن أضرار الطرق</h1>
    <p class="hero-sub">
        تحليل فوري لحالة الطرق وتحديد أولويات الصيانة، مع التحقق التلقائي لاستبعاد الصور غير المتعلقة بالطرق.
    </p>
</div>
""", unsafe_allow_html=True)

# اختيار مصدر الصورة
option = st.radio(
    "اختر طريقة إدخال الصورة:",
    ("رفع صورة من الاستوديو", "التقاط صورة بالكاميرا مباشرة"),
    horizontal=True
)

if option == "التقاط صورة بالكاميرا مباشرة":
    uploaded_file = st.camera_input("وجّه الكاميرا نحو الشارع والتقط الصورة")
else:
    uploaded_file = st.file_uploader(
        "اختر صورة للتحليل (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"]
    )

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="الصورة المدخلة للفحص", use_container_width=True)

    with st.spinner("جاري تحليل الصورة عبر الشبكة العصبية..."):
        img = image.convert("RGB").resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)[0]
        top_idx = int(np.argmax(predictions))
        confidence_pct = float(predictions[top_idx]) * 100

    if top_idx == 0:
        card_class = "res-intact"
        icon = "✅"
        recommendation = "التوصية الهندسية: حالة الأسفلت جيدة ومستقرة ولا يتطلب أعمال صيانة حالياً."
    elif top_idx == 1:
        card_class = "res-damaged"
        icon = "🚨"
        recommendation = "التوصية الهندسية: رُصدت مؤشرات تلف أو تشققات/حفر؛ يُنصح بجدولة صيانة ذات أولوية عالية لضمان سلامة المركبات."
    else:
        card_class = "res-notroad"
        icon = "⛔"
        recommendation = "التنبيه: الصورة المدخلة لا تمثل سطح طريق. يرجى إدخال صورة واضحة لشارع أو طريق لإجراء الفحص."

    st.markdown(f"""
    <div class="result-card {card_class}">
        <div class="res-header">
            <div class="res-label">{icon} {CLASS_NAMES[top_idx]}</div>
            <div class="res-conf">نسبة الثقة: {confidence_pct:.1f}%</div>
        </div>
        <p class="res-rec">{recommendation}</p>
    </div>
    """, unsafe_allow_html=True)

    # تفصيل نسب الاحتمالات لجميع الفئات الثلاث
    st.markdown('<div class="prob-box"><div class="prob-title">📊 توزيع احتمالات التصنيف لجميع الفئات</div>', unsafe_allow_html=True)
    for idx, label in enumerate(CLASS_NAMES):
        prob_val = float(predictions[idx])
        st.write(f"**{label}** — `{prob_val * 100:.1f}%`")
        st.progress(min(max(prob_val, 0.0), 1.0))
    st.markdown("</div>", unsafe_allow_html=True)
