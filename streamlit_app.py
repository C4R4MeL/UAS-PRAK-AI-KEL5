import csv
import json
import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

THRESH, LOG, IMG_SIZE = 0.60, "monitoring_log.csv", (224, 224)

CLASS_INFO = {
    "cardboard": {
        "label": "Kardus",
        "eng": "Cardboard",
        "color": "#8DB600",
        "tip": "Lipat kardus hingga pipih, pastikan kering dan bebas sisa makanan sebelum didaur ulang.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg>',
    },
    "glass": {
        "label": "Kaca",
        "eng": "Glass",
        "color": "#0E7490",
        "tip": "Bilas wadah kaca dari sisa cairan dan pisahkan tutup logam/plastiknya sebelum disetor.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2h4"/><path d="M10 2v4.5L7 10v10a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2V10l-3-3.5V2"/><path d="M7 14h10"/></svg>',
    },
    "metal": {
        "label": "Logam",
        "eng": "Metal",
        "color": "#475569",
        "tip": "Kosongkan dan bilas kaleng logam; pipihkan jika memungkinkan untuk menghemat ruang.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="6" ry="2.5"/><path d="M6 5v14c0 1.38 2.69 2.5 6 2.5s6-1.12 6-2.5V5"/><path d="M6 12c0 1.38 2.69 2.5 6 2.5s6-1.12 6-2.5"/></svg>',
    },
    "paper": {
        "label": "Kertas",
        "eng": "Paper",
        "color": "#0D9488",
        "tip": "Kumpulkan kertas dalam kondisi kering dan tidak berminyak agar serat kertas dapat didaur ulang.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>',
    },
    "plastic": {
        "label": "Plastik",
        "eng": "Plastic",
        "color": "#65A30D",
        "tip": "Bersihkan sisa isi botol/kemasan plastik, lepaskan label jika perlu, lalu remas agar ringkas.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3h6"/><path d="M10 3v3l-2.5 3.5V20a2 2 0 0 0 2 2h5a2 2 0 0 0 2-2V9.5L14 6V3"/><path d="M8 13h8"/></svg>',
    },
    "trash": {
        "label": "Residu",
        "eng": "Trash",
        "color": "#B45309",
        "tip": "Buang ke tempat sampah residu/umum karena jenis ini sulit atau tidak dapat didaur ulang.",
        "svg": '<svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>',
    },
}

st.set_page_config(
    page_title="REPURPOSE AI — Klasifikasi Jenis Sampah",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean light editorial canvas */
    .stApp {
        background-color: #FFFFFF;
        color: #1F2937;
    }
    header[data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(8px);
    }
    .block-container {
        padding-top: 4.2rem;
        padding-bottom: 3rem;
        max-width: 1080px;
    }

    /* Top Minimal Navbar */
    .top-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0 0 1.1rem 0;
        border-bottom: 1px solid #F1F5F9;
        margin-bottom: 1.4rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-weight: 800;
        font-size: 0.95rem;
        letter-spacing: 0.08em;
        color: #0E4D45;
        text-transform: uppercase;
    }
    .brand-mark {
        width: 26px;
        height: 26px;
        border-radius: 6px;
        background: linear-gradient(135deg, #0E4D45 50%, #8DB600 50%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 0.8rem;
    }
    .nav-links {
        display: flex;
        gap: 1.8rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: #64748B;
        text-transform: uppercase;
    }
    .nav-links a {
        text-decoration: none;
        color: #64748B;
        transition: color 0.15s ease;
    }
    .nav-links a:hover {
        color: #0E4D45;
    }
    .nav-links a.active {
        color: #0E4D45;
        border-bottom: 2px solid #8DB600;
        padding-bottom: 3px;
    }

    /* Editorial Hero with Watermark Background Text */
    .hero-wrap {
        position: relative;
        padding: 1.8rem 0 2.4rem 0;
        margin-bottom: 1.2rem;
    }
    .hero-watermark {
        font-size: clamp(3.6rem, 8.5vw, 6.4rem);
        font-weight: 800;
        color: #EFEFEF;
        letter-spacing: -0.04em;
        line-height: 0.95;
        user-select: none;
        margin-bottom: -1.6rem;
    }
    .hero-statement {
        position: relative;
        z-index: 2;
        max-width: 680px;
        font-size: clamp(1.25rem, 2.2vw, 1.55rem);
        font-weight: 700;
        line-height: 1.42;
        color: #0E4D45;
        margin-left: 0.25rem;
    }
    .hero-statement .lime {
        color: #8DB600;
    }

    /* Numbered Editorial Section Header (01, 02, 03) */
    .sec-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 2rem;
        margin: 2.2rem 0 1.4rem 0;
        flex-wrap: wrap;
    }
    .sec-left {
        display: flex;
        align-items: baseline;
        gap: 0.9rem;
    }
    .sec-num {
        font-size: 1.65rem;
        font-weight: 800;
        color: #8DB600;
        line-height: 1;
    }
    .sec-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #E5E7EB;
        line-height: 1.05;
        letter-spacing: -0.02em;
    }
    .sec-desc {
        max-width: 440px;
        font-size: 0.88rem;
        line-height: 1.6;
        color: #6B7280;
        padding-top: 0.2rem;
    }

    /* Upload & Result Panels */
    .editorial-panel {
        background: #FAFAFA;
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 1.5rem;
    }
    .result-editorial {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #8DB600;
        border-radius: 16px;
        padding: 1.6rem;
        box-shadow: 0 10px 30px rgba(14, 77, 69, 0.05);
    }
    .res-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        margin-bottom: 0.8rem;
    }
    .res-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #8DB600;
    }
    .res-name {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0E4D45;
        margin: 0.1rem 0 0 0;
        letter-spacing: -0.02em;
    }
    .res-pill {
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .pill-ok {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .pill-warn {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .res-score {
        font-size: 2.5rem;
        font-weight: 800;
        color: #0E4D45;
        line-height: 1.05;
        margin: 0.35rem 0 0.9rem 0;
    }
    .res-tip {
        background: #F6F8F5;
        border-left: 3px solid #8DB600;
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        font-size: 0.88rem;
        color: #374151;
        line-height: 1.5;
        margin-bottom: 1.1rem;
    }

    /* Probability Bars */
    .prob-item {
        margin-bottom: 0.55rem;
    }
    .prob-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 0.2rem;
    }
    .prob-bg {
        width: 100%;
        height: 7px;
        background: #EEF2F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fg {
        height: 100%;
        border-radius: 999px;
    }

    /* Lower Soft-Gray Band (like Section 02 & Circular Icons in reference) */
    .soft-band {
        background: #F6F7F6;
        border-radius: 22px;
        padding: 2rem 2.2rem 2.4rem 2.2rem;
        margin-top: 2.5rem;
    }
    .circle-grid {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 1rem;
        margin-top: 1.5rem;
        text-align: center;
    }
    .process-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.2rem;
        margin-top: 1.5rem;
        text-align: center;
    }
    @media (max-width: 900px) {
        .circle-grid { grid-template-columns: repeat(3, 1fr); }
        .process-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .circle-badge {
        width: 82px;
        height: 82px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 1.5px solid #D9E6B3;
        margin: 0 auto 0.65rem auto;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 14px rgba(14, 77, 69, 0.04);
    }
    .circle-badge svg {
        width: 34px;
        height: 34px;
    }
    .circle-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #0E4D45;
    }
    .circle-sub {
        font-size: 0.74rem;
        color: #6B7280;
    }
    .method-intro {
        text-align: center;
        font-size: 0.95rem;
        font-weight: 700;
        color: #0E4D45;
        margin: 2.4rem 0 0.4rem 0;
    }
    .method-intro span {
        color: #8DB600;
    }

    /* Streamlit File Uploader subtle polish */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF;
        border: 1.5px dashed #CBD5E1;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


def read_log():
    if not os.path.exists(LOG):
        return pd.DataFrame(columns=["time", "pred", "conf", "low_conf"])
    try:
        return pd.read_csv(LOG)
    except Exception:
        return pd.DataFrame(columns=["time", "pred", "conf", "low_conf"])


def render_html(html: str):
    """Render raw HTML without CommonMark treating 4-space indentation as code blocks."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


model, classes = load_model()

# --- Top Navigation Bar ---
st.markdown(
    """
    <div class="top-nav">
        <div class="brand">
            <span class="brand-mark">♻</span>
            <span>REPURPOSE AI</span>
        </div>
        <div class="nav-links">
            <a class="active" href="#klasifikasi">KLASIFIKASI</a>
            <a href="#kategori">KATEGORI</a>
            <a href="#proses">PROSES CNN</a>
            <a href="#riwayat">RIWAYAT</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Hero Section with Watermark ---
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-watermark">Our Process</div>
        <div class="hero-statement">
            Sistem klasifikasi cerdas berbasis <span class="lime">Deep Learning CNN</span>
            yang mengenali jenis sampah dari foto Anda dan mengubahnya menjadi
            <span class="lime">keputusan pemilahan</span> yang tepat di awal siklus daur ulang.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Section 01: Waste Identification ---
st.markdown(
    """
    <div id="klasifikasi" class="sec-head">
        <div class="sec-left">
            <span class="sec-num">01</span>
            <span class="sec-title">Waste<br>Classification</span>
        </div>
        <div class="sec-desc">
            Unggah satu foto objek sampah berformat JPG atau PNG. Model transfer learning
            <strong>EfficientNetB0</strong> akan memproses citra berukuran 224×224 piksel dan
            menampilkan kelas dengan probabilitas tertinggi.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1, 1.15], gap="large")

with col_left:
    file = st.file_uploader(
        "Unggah foto satu objek sampah (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
        help="Gunakan foto dengan pencahayaan baik dan satu objek utama.",
    )
    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, caption=f"Input Citra • {img.width} × {img.height} px", width="stretch")
    else:
        st.markdown(
            """
            <div class="editorial-panel" style="text-align:center; padding:2.6rem 1.2rem;">
                <div style="font-size:2rem; margin-bottom:0.4rem;">📷</div>
                <div style="font-weight:700; color:#0E4D45; margin-bottom:0.25rem;">Siap Menganalisis Foto</div>
                <div style="font-size:0.84rem; color:#6B7280;">
                    Pilih gambar sampah di atas untuk memulai inferensi model CNN secara langsung.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_right:
    if file:
        with st.spinner("Mengklasifikasikan citra dengan EfficientNetB0..."):
            x = np.array(img.resize(IMG_SIZE), dtype="float32")[None]
            p = model.predict(x, verbose=0)[0]

        top = int(p.argmax())
        pred_class = classes[top]
        conf = float(p[top])
        log_prediction(pred_class, conf)

        info = CLASS_INFO.get(
            pred_class,
            {"label": pred_class, "eng": pred_class, "color": "#0E4D45", "tip": "Kelola sesuai kategori."},
        )
        is_high = conf >= THRESH
        pill_cls = "pill-ok" if is_high else "pill-warn"
        pill_txt = "Keyakinan Tinggi" if is_high else "Perlu Verifikasi"

        st.markdown(
            f"""
            <div class="result-editorial">
                <div class="res-top">
                    <div>
                        <div class="res-kicker">Hasil Prediksi Model</div>
                        <div class="res-name">{info['label']} <span style="font-weight:500; color:#9CA3AF; font-size:1.1rem;">/ {info['eng']}</span></div>
                    </div>
                    <span class="res-pill {pill_cls}">{pill_txt}</span>
                </div>
                <div style="font-size:0.78rem; color:#6B7280;">Skor Keyakinan</div>
                <div class="res-score">{conf:.1%}</div>
                <div class="res-tip">
                    <strong style="color:#0E4D45;">Saran Pengelolaan:</strong> {info['tip']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not is_high:
            st.warning(
                "Keyakinan model di bawah 60%, hasil mungkin keliru. "
                "Coba foto ulang dengan latar lebih bersih dan pencahayaan terang."
            )

        st.markdown(
            "<div style='font-size:0.82rem; font-weight:700; color:#0E4D45; margin:1.1rem 0 0.6rem 0; letter-spacing:0.04em; text-transform:uppercase;'>Distribusi Probabilitas Kelas</div>",
            unsafe_allow_html=True,
        )
        sorted_probs = sorted(zip(classes, p), key=lambda item: float(item[1]), reverse=True)
        bars = []
        for cls_name, prob in sorted_probs:
            pct = float(prob) * 100
            c_info = CLASS_INFO.get(cls_name, {"label": cls_name, "eng": cls_name, "color": "#8DB600"})
            bars.append(
                f"""
                <div class="prob-item">
                    <div class="prob-meta">
                        <span>{c_info['label']} ({c_info['eng']})</span>
                        <span>{pct:.1f}%</span>
                    </div>
                    <div class="prob-bg">
                        <div class="prob-fg" style="width:{pct:.2f}%; background:{c_info['color']};"></div>
                    </div>
                </div>
                """
            )
        render_html("".join(bars))
    else:
        st.markdown(
            """
            <div class="result-editorial" style="border-top-color:#CBD5E1; text-align:center; padding:3.4rem 1.6rem;">
                <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.12em; color:#8DB600; text-transform:uppercase; margin-bottom:0.5rem;">
                    Output Klasifikasi
                </div>
                <div style="font-size:1.2rem; font-weight:700; color:#0E4D45; margin-bottom:0.4rem;">
                    Menunggu Gambar Unggahan
                </div>
                <div style="font-size:0.86rem; color:#6B7280; max-width:340px; margin:0 auto;">
                    Hasil kelas sampah, tingkat keyakinan, saran penanganan, dan grafik probabilitas akan ditampilkan di panel ini.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- Section 02: Soft-Gray Band (Categories & 4 Processing Methods) ---
category_cards = []
for c in classes:
    ci = CLASS_INFO[c]
    category_cards.append(
        f"""
        <div>
            <div class="circle-badge">{ci['svg']}</div>
            <div class="circle-title">{ci['label']}</div>
            <div class="circle-sub">{ci['eng']}</div>
        </div>
        """
    )

render_html(
    f"""
    <div class="soft-band">
        <div id="kategori" class="sec-head" style="margin-top:0;">
            <div class="sec-left">
                <span class="sec-num">02</span>
                <span class="sec-title" style="color:#D1D5DB;">Collection<br>&amp; Sorting</span>
            </div>
            <div class="sec-desc">
                Model dilatih menggunakan dataset <strong>TrashNet</strong> yang terdiri dari enam kategori
                utama sampah agar proses pemilahan awal dapat dilakukan secara cepat dan konsisten.
            </div>
        </div>
        <div class="circle-grid">
            {''.join(category_cards)}
        </div>
        <div id="proses" class="method-intro">
            Terdapat <span>empat tahapan utama</span> dalam alur kerja AI kami:
        </div>
        <div class="process-grid">
            <div>
                <div class="circle-badge">
                    <svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                </div>
                <div class="circle-title">Unggah Citra</div>
                <div class="circle-sub">Input JPG / PNG</div>
            </div>
            <div>
                <div class="circle-badge">
                    <svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/><path d="M3 9h18"/></svg>
                </div>
                <div class="circle-title">Preprocessing</div>
                <div class="circle-sub">Resize 224 × 224 RGB</div>
            </div>
            <div>
                <div class="circle-badge">
                    <svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v4"/><path d="M12 18v4"/><path d="m4.93 4.93 2.83 2.83"/><path d="m16.24 16.24 2.83 2.83"/><path d="M2 12h4"/><path d="M18 12h4"/></svg>
                </div>
                <div class="circle-title">Inferensi CNN</div>
                <div class="circle-sub">EfficientNetB0</div>
            </div>
            <div>
                <div class="circle-badge">
                    <svg viewBox="0 0 24 24" fill="none" stroke="#0E4D45" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
                </div>
                <div class="circle-title">Pemilahan &amp; Log</div>
                <div class="circle-sub">Ambang Keyakinan 60%</div>
            </div>
        </div>
    </div>
    """
)

# --- Monitoring Log Section ---
st.markdown("<div id='riwayat' style='height:1.2rem;'></div>", unsafe_allow_html=True)
with st.expander("📋 Riwayat Prediksi (monitoring_log.csv)", expanded=False):
    log_df = read_log()
    if log_df.empty:
        st.caption("Belum ada riwayat prediksi yang tercatat.")
    else:
        display_df = log_df.iloc[::-1].head(15).copy()
        display_df.columns = ["Waktu", "Prediksi", "Keyakinan", "Keyakinan Rendah"]
        display_df["Keyakinan"] = display_df["Keyakinan"].map(lambda v: f"{v:.1%}")
        display_df["Keyakinan Rendah"] = display_df["Keyakinan Rendah"].map(lambda v: "Ya" if v == 1 else "Tidak")
        st.dataframe(display_df, width="stretch", hide_index=True)

        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Log CSV",
            data=csv_bytes,
            file_name="monitoring_log.csv",
            mime="text/csv",
        )
