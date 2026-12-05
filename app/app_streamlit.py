"""Веб-демо: загрузите фото машины и посмотрите, что нашла модель.

Запуск из корня проекта:
    streamlit run app/app_streamlit.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src.condition import LABELS_RU, assess  # noqa: E402
from src.detector import detect, load_model  # noqa: E402
from src.paths import DATA_DIR, WEIGHTS_PATH  # noqa: E402

st.set_page_config(page_title="Состояние автомобиля по фото", layout="wide")


@st.cache_resource
def get_model():
    return load_model(WEIGHTS_PATH)


st.title("Состояние автомобиля по фото")
st.caption("Модель YOLO11-seg ищет вмятины, царапины и грязь и обводит их на фото.")

try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    conf = st.slider("Порог уверенности", 0.05, 0.9, 0.25, 0.05,
                     help="Чем ниже порог, тем больше находок, но и больше ложных срабатываний")
    uploaded = st.file_uploader("Фото машины", type=["jpg", "jpeg", "png", "webp"])
    examples = sorted((DATA_DIR / "test" / "images").glob("*.jpg"))
    example = None
    if uploaded is None and examples:
        example = st.selectbox(
            "…или пример из тестовой выборки",
            examples,
            format_func=lambda p: f"Пример {examples.index(p) + 1}",
        )

if uploaded is not None:
    image = Image.open(uploaded)
elif example is not None:
    image = Image.open(example)
else:
    st.info("Загрузите фото в панели слева.")
    st.stop()

detections, annotated = detect(model, image, conf=conf)
condition = assess(detections, min_confidence=conf)

if condition.damaged or condition.dirty:
    st.warning(condition.summary().capitalize())
else:
    st.success(condition.summary().capitalize())

left, right = st.columns(2)
left.image(image, caption="Исходное фото", width="stretch")
right.image(annotated, caption="Что нашла модель", width="stretch")

if detections:
    st.subheader("Находки")
    st.table([
        {"Тип": LABELS_RU.get(d.label, d.label), "Уверенность": f"{d.confidence:.0%}"}
        for d in sorted(detections, key=lambda d: -d.confidence)
    ])

st.caption(
    "Модель обучена на небольшом датасете (194 фото) и может ошибаться, "
    "особенно на грязи и при необычном освещении. Используйте результат как подсказку."
)
