import csv, json, os, time
import numpy as np
import streamlit as st
from PIL import Image

THRESH, LOG, IMG_SIZE = 0.60, "monitoring_log.csv", (224, 224)

st.set_page_config(page_title="Klasifikasi Jenis Sampah", page_icon="♻️")


@st.cache_resource
def load_model():
    from tensorflow import keras
    model = keras.models.load_model("model_sampah.keras")
    with open("classes.json") as f:
        return model, json.load(f)


def log_prediction(pred, conf):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "pred", "conf", "low_conf"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), pred, round(conf, 4), int(conf < THRESH)])


st.title("♻️ Klasifikasi Jenis Sampah (CNN)")
st.caption("Unggah foto satu jenis sampah. Model: transfer learning (UAS Praktikum AI).")

model, classes = load_model()
file = st.file_uploader("Foto sampah", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    x = np.array(img.resize(IMG_SIZE), dtype="float32")[None]
    p = model.predict(x, verbose=0)[0]
    top = int(p.argmax()); conf = float(p[top])
    log_prediction(classes[top], conf)

    st.subheader(f"Prediksi: {classes[top]} ({conf:.0%})")
    if conf < THRESH:
        st.warning("Keyakinan rendah, hasil mungkin keliru. Coba foto yang lebih jelas dengan satu objek.")
    st.bar_chart({c: float(v) for c, v in zip(classes, p)})
