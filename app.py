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
        margin: 0 0 8
