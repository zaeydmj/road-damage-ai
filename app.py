import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="فحص الطرق بالذكاء الاصطناعي", page_icon="🛣️", layout="centered")

@st.cache_resource
def load_road_model():
    return tf.keras.models.load_model('road_model.keras')

model = load_road_model()

CLASS_NAMES = [
    'شارع سليم (Intact Road)',
    'شارع تالف / حفر (Damaged Road)'
]

st.title("🛣️ النظام الذكي للكشف عن أضرار الطرق")
st.write("مشروع تخرج: نظام رؤية حاسوبية مبني على التعلم العميق (MobileNetV2) لتصنيف حالة الطرق وتحديد أولويات الصيانة.")

option = st.radio("اختر طريقة إدخال الصورة:", ("رفع صورة من الاستوديو", "التقاط صورة بالكاميرا مباشرة"))

if option == "التقاط صورة بالكاميرا مباشرة":
    uploaded_file = st.camera_input("وجّه الكاميرا نحو الشارع والتقط الصورة")
else:
    uploaded_file = st.file_uploader("اختر صورة للشارع (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="الصورة المدخلة للفحص", use_container_width=True)
    
    with st.spinner("جاري تحليل سطح الطريق..."):
        img = image.convert("RGB").resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array)[0]
        top_idx = np.argmax(predictions)
        confidence_pct = predictions[top_idx] * 100

    st.subheader("نتيجة التحليل:")
    if top_idx == 0:
        st.success(f"✅ الحالة: {CLASS_NAMES[0]} — نسبة الثقة: {confidence_pct:.1f}%")
        st.info("📋 التوصية الهندسية: حالة الأسفلت جيدة ولا يتطلب أعمال صيانة حالياً.")
    else:
        st.error(f"🚨 تنبيه: {CLASS_NAMES[1]} — نسبة الثقة: {confidence_pct:.1f}%")
        st.warning("📋 التوصية الهندسية: بحاجة إلى صيانة (أولوية عالية) لضمان سلامة المركبات.")