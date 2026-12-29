"""SkyID — Klasifikasi Pesawat Indonesia (Streamlit web app).

Final Exam Machine Learning 2026.
Model: CNN from scratch, EfficientNetV2-B0, ConvNeXt-Tiny, dan ensemble, dengan Grad-CAM.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ASSET_DIR = BASE_DIR / "assets"
EXAMPLE_DIR = ASSET_DIR / "examples"

MODEL_LABELS = {
    "cnn_scratch": "CNN (from scratch)",
    "efficientnetv2b0": "EfficientNetV2-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}
ENSEMBLE = "Ensemble (EffNet + ConvNeXt)"
ENSEMBLE_KEYS = ["efficientnetv2b0", "convnext_tiny"]

CLASS_INFO = {
    "Airbus": "Pabrikan pesawat sipil asal Eropa. Keluarga A320/A330 banyak dipakai maskapai Indonesia.",
    "ATR": "Pesawat turboprop regional buatan Prancis-Italia (mis. ATR 72) untuk rute jarak pendek.",
    "Boeing": "Pabrikan pesawat sipil asal Amerika Serikat. Seri 737 paling umum di Indonesia.",
    "C130": "Lockheed C-130 Hercules, pesawat angkut militer bermesin empat baling-baling.",
    "F16": "General Dynamics F-16 Fighting Falcon, pesawat tempur bermesin tunggal.",
    "Grob": "Grob G 120TP, pesawat latih dasar bermesin turboprop.",
    "KAI": "Pesawat buatan Korea Aerospace Industries, mis. pesawat latih KT-1 atau T-50.",
    "Sukhoi": "Pesawat tempur buatan Rusia seperti Su-27 dan Su-30.",
}

# Kategori operasional tiap kelas (untuk pemantauan lalu lintas udara)
CATEGORY = {
    "Airbus": ("Sipil", "Jet penumpang"),
    "Boeing": ("Sipil", "Jet penumpang"),
    "ATR": ("Sipil", "Turboprop regional"),
    "C130": ("Militer", "Angkut"),
    "F16": ("Militer", "Tempur"),
    "Sukhoi": ("Militer", "Tempur"),
    "Grob": ("Militer", "Latih"),
    "KAI": ("Militer", "Latih"),
}
CAT_COLOR = {"Sipil": "#2323ff", "Militer": "#ff6b2c"}
RADAR = "#2323ff"          # warna utama: biru elektrik
RADAR_DIM = "#c9cdf0"
MODEL_COLORS = ["#2323ff", "#ff6b2c", "#8b5cf6", "#ec4899"]

st.set_page_config(page_title="SkyID — Klasifikasi Pesawat", page_icon="✈️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
    :root { --blue:#2323ff; --blue2:#5b5bff; --ink:#0f1b3d; --mut:#6b7392; --soft:#f3f4fb; --line:#e6e8f3;
            --orange:#ff6b2c; --pink:#ec4899; --purple:#8b5cf6; --sans:'Poppins',Inter,system-ui,sans-serif;
            --grad:linear-gradient(90deg,#ff8a2c,#ec4899 45%,#8b5cf6 75%,#2323ff); }

    .stApp { background:
        radial-gradient(ellipse 45% 35% at 92% 0%, rgba(139,92,246,.10), transparent 70%),
        radial-gradient(ellipse 40% 30% at 0% 30%, rgba(255,138,44,.08), transparent 70%), #ffffff; color: var(--ink); }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.2rem; max-width: 1320px; }

    html, body, .stApp, .stMarkdown, p, li, label, input, textarea, h1, h2, h3, h4,
    [data-testid="stCaptionContainer"] { font-family: var(--sans) !important; }
    h1, h2, h3, h4 { color: var(--ink) !important; font-weight: 700 !important; letter-spacing: -.01em; }
    h2, h3 { font-size: 1.55rem !important; }
    h2::after, h3::after { content:""; display:inline-block; margin-left:.55rem; width:34px; height:8px; vertical-align:middle;
      background: radial-gradient(circle 4px at 4px 4px,#8b5cf6 98%,transparent) 0 0/13px 8px repeat-x; opacity:.9; }
    a { color: var(--blue) !important; }

    /* ---------- tab = bar menu di bawah kartu pencarian ---------- */
    [data-baseweb="tab-list"] { gap: .4rem; background:#fff; border:1px solid var(--line); border-radius:16px; padding:.35rem .5rem;
      box-shadow: 0 18px 40px rgba(35,35,255,.08); }
    [data-baseweb="tab"] { font-weight:600 !important; padding:.65rem 1rem !important; border-radius:12px; color:var(--ink) !important;
      background: transparent !important; }
    [data-baseweb="tab"][aria-selected="true"] { color: var(--blue) !important; background: #eef0ff !important; }
    [data-baseweb="tab-highlight"] { background: var(--blue) !important; height: 3px !important; border-radius: 3px; }
    [data-baseweb="tab-border"] { display:none; }

    /* ---------- kartu, metrik, input ---------- */
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding: 1rem 1.15rem; border-radius: 18px;
      box-shadow: 0 14px 34px rgba(15,27,61,.06); }
    [data-testid="stMetricLabel"] p { font-size:.78rem !important; color: var(--mut) !important; font-weight:500; }
    [data-testid="stMetricValue"] { font-weight:800; color: var(--ink); font-size: 2rem !important; }
    [data-testid="stFileUploaderDropzone"] { background: #f6f7ff; border: 1.5px dashed #b9bdf7; border-radius: 16px; }
    [data-testid="stImage"] img { border-radius: 16px; box-shadow: 0 18px 40px rgba(15,27,61,.14); }
    [data-testid="stImageCaption"], [data-testid="caption"] { font-weight:600; font-size:.75rem !important; color: var(--mut) !important; }
    [data-testid="stDataFrame"], [data-testid="stExpander"] { border:1px solid var(--line); border-radius: 14px; }
    [data-testid="stAlert"] { border-radius: 14px; }
    .stButton button, .stDownloadButton button { font-weight:600; background: var(--blue) !important; color:#fff !important;
      border:none !important; border-radius: 10px; padding:.6rem 1.3rem; box-shadow: 0 12px 26px rgba(35,35,255,.35); }
    .stButton button:hover { background: #1414d6 !important; transform: translateY(-1px); }
    [data-testid="stSlider"] [role="slider"] { background: var(--blue); box-shadow: 0 0 0 5px rgba(35,35,255,.15); }

    section[data-testid="stSidebar"] { background: #f7f8fd; border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] h2 { font-size: 1.3rem !important; }
    section[data-testid="stSidebar"] h2::after { display:none; }

    /* ---------- boarding pass (hasil prediksi) ---------- */
    .bp-head { display:flex; justify-content:space-between; font-size:.78rem; font-weight:600; color:var(--mut); margin:.6rem 0 .5rem; }
    .bp-head b { color: var(--blue); }
    .bp { position:relative; display:grid; grid-template-columns: 1fr 250px; background:#fff; border-radius:24px; color:var(--ink);
      box-shadow: 0 30px 60px rgba(15,27,61,.12), 0 0 0 1px var(--line); animation: rise .6s cubic-bezier(.2,.8,.2,1); margin:0 0 1.2rem; }
    .bp-main { padding: 1.4rem 1.7rem 1.3rem; position:relative; }
    .bp-top { display:flex; justify-content:space-between; align-items:center; }
    .bp-chip { background: var(--blue); color:#fff; font-size:.78rem; font-weight:600; padding:.32rem .8rem; border-radius:4px; }
    .bp-chip.mil { background: var(--orange); }
    .bp-top .rt { font-weight:700; font-size:.95rem; } .bp-top .rt i { color: var(--blue); font-style:normal; margin: 0 .3rem; }
    .bp-name { font-size:3.4rem; font-weight:800; line-height:1.05; margin:.7rem 0 .2rem; letter-spacing:-.02em; }
    .bp-sub { color: var(--mut); font-size:.88rem; }
    .bp-fields { display:grid; grid-template-columns: repeat(4, 1fr); gap:.8rem 1rem; margin-top:1rem; }
    .bp-f small, .bp-stub small { display:block; font-size:.7rem; color:var(--mut); }
    .bp-f b { font-size:1rem; font-weight:600; }
    .bp-meter { height:8px; background:#eef0f8; margin-top:1.1rem; position:relative; overflow:hidden; border-radius:8px; }
    .bp-meter i { position:absolute; inset:0 auto 0 0; background: var(--grad); border-radius:8px; animation: fill 1.1s ease-out; }
    .bp-stub { border-left:2px dashed #d5d8e8; padding:1.4rem 1.3rem; display:flex; flex-direction:column; justify-content:space-between; position:relative; }
    .bp-stub::before, .bp-stub::after { content:""; position:absolute; left:-13px; width:24px; height:24px; border-radius:50%; background:#fff;
      box-shadow: inset 0 0 0 1px var(--line); }
    .bp-stub::before { top:-12px; } .bp-stub::after { bottom:-12px; }
    .bp-stub b { display:block; font-size:1.45rem; font-weight:800; line-height:1.1; }
    .bp-route { display:flex; align-items:flex-end; justify-content:space-between; margin:.4rem 0; }
    .bp-route div { text-align:center; } .bp-route b { font-size:.95rem; } .bp-route span { display:block; font-size:.7rem; color:var(--mut); }
    .bp-arc { flex:1; height:30px; margin:0 .4rem 16px; border-top:2px dotted #3b3b4f; border-radius:50% 50% 0 0; position:relative; }
    .bp-arc i { position:absolute; top:-12px; left:46%; font-style:normal; color: var(--orange); animation: bob 2.4s ease-in-out infinite; }
    .bp-code { height:58px; margin-top:.4rem; border-radius:3px;
      background: var(--grad);
      -webkit-mask: repeating-linear-gradient(90deg,#000 0 2px,transparent 2px 4px,#000 4px 5px,transparent 5px 8px,#000 8px 11px,transparent 11px 13px,#000 13px 14px,transparent 14px 17px);
              mask: repeating-linear-gradient(90deg,#000 0 2px,transparent 2px 4px,#000 4px 5px,transparent 5px 8px,#000 8px 11px,transparent 11px 13px,#000 13px 14px,transparent 14px 17px); }
    .bp-code.dark { background: linear-gradient(90deg,#0f1b3d 55%, var(--pink) 75%, var(--purple)); }
    .st-lock { color:#16a34a !important; } .st-track { color: var(--blue) !important; } .st-warn { color:#ea580c !important; animation: blink 1s steps(2,start) infinite; }
    .info-line { font-size:.98rem; color:var(--ink); background:#f6f7ff; border-left:4px solid var(--blue); border-radius:0 12px 12px 0;
      padding:.65rem 1rem; margin:.4rem 0 1rem; }

    /* ---------- papan model ---------- */
    .mstrip { display:grid; grid-template-columns: 6px 1.4fr 1.6fr 1.3fr 1.1fr; align-items:center; margin:.5rem 0; background:#fff;
      border:1px solid var(--line); border-radius:16px; box-shadow: 0 10px 26px rgba(15,27,61,.06); animation: rise .5s ease-out both; overflow:hidden; }
    .mstrip .bar { align-self:stretch; background: var(--c); }
    .mstrip .cell { padding:.75rem 1rem; }
    .mstrip .m { font-size:.8rem; font-weight:600; color:var(--mut); }
    .mstrip .a { font-size:1.3rem; font-weight:800; color:var(--ink); line-height:1.15; }
    .mstrip .a span, .mstrip .s span { display:block; font-size:.7rem; font-weight:500; color:var(--mut); }
    .mstrip .c { font-size:1.1rem; font-weight:700; color:var(--ink); }
    .mstrip .s { font-size:.82rem; font-weight:700; }
    .meter { height:6px; background:#eef0f8; margin-top:.35rem; position:relative; overflow:hidden; border-radius:6px; }
    .meter > i { position:absolute; inset:0 auto 0 0; background: var(--grad); border-radius:6px; animation: fill .9s ease-out; }
    .board-head { display:grid; grid-template-columns: 6px 1.4fr 1.6fr 1.3fr 1.1fr; font-size:.72rem; font-weight:600; color:var(--mut); margin-top:.7rem; }
    .board-head span { padding:0 1rem; }

    @keyframes rise { from { opacity:0; transform: translateY(16px); } to { opacity:1; transform:none; } }
    @keyframes fill { from { width:0 !important; } }
    @keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
    @keyframes blink { to { visibility:hidden; } }
    @media (max-width: 860px) {
      .bp { grid-template-columns: 1fr; } .bp-stub { border-left:none; border-top:2px dashed #d5d8e8; }
      .bp-fields { grid-template-columns: repeat(2, 1fr); } .bp-name { font-size:2.5rem; }
    }

    /* ---------- tanpa sidebar ---------- */
    section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] { display:none !important; }

    /* ---------- bar kontrol ---------- */
    .st-key-ctrl { background:#fff; border:1px solid var(--line); border-radius:20px; padding: .9rem 1.3rem .5rem;
      box-shadow: 0 24px 50px rgba(35,35,255,.10); margin: -.4rem 0 1.4rem; animation: rise .8s .4s both; position:relative; overflow:hidden; }
    .st-key-ctrl::before { content:""; position:absolute; left:0; top:0; height:3px; width:100%; background: var(--grad);
      background-size:200% 100%; animation: flow 4s linear infinite; }
    .st-key-ctrl [data-testid="stWidgetLabel"] p { font-size:.75rem !important; font-weight:600; color: var(--mut) !important; }
    .st-key-ctrl [role="radiogroup"] label { background:#f3f4fb; border-radius:10px; padding:.35rem .75rem !important; margin-right:.3rem;
      transition: background .2s, transform .2s; }
    .st-key-ctrl [role="radiogroup"] label:hover { transform: translateY(-2px); background:#e8eaff; }
    .st-key-ctrl [role="radiogroup"] label:has(input:checked) { background: var(--blue); }
    .st-key-ctrl [role="radiogroup"] label:has(input:checked) p { color:#fff !important; }
    @keyframes flow { to { background-position: 200% 0; } }

    /* ---------- animasi umum ---------- */
    [data-testid="stTabs"] [role="tabpanel"] { animation: rise .55s ease-out both; }
    [data-testid="stImage"] img { transition: transform .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s; }
    [data-testid="stImage"] img:hover { transform: translateY(-6px) scale(1.02); box-shadow: 0 26px 50px rgba(35,35,255,.22); }
    [data-testid="stMetric"] { transition: transform .3s, box-shadow .3s; animation: rise .6s ease-out both; }
    [data-testid="stMetric"]:hover { transform: translateY(-5px); box-shadow: 0 24px 44px rgba(35,35,255,.14); }
    h2::after, h3::after { animation: dots 1.6s linear infinite; }
    @keyframes dots { to { background-position: 13px 0; } }
    .stApp::after { content:"✈"; position:fixed; top:14px; left:-40px; font-size:16px; color:rgba(35,35,255,.35); z-index:0;
      pointer-events:none; animation: cross 22s linear infinite; }
    @keyframes cross { 0% { left:-40px; top:18px; } 100% { left:105%; top:4px; } }

    /* ---------- tiket keluar dari "mesin cetak" ---------- */
    .bp-slot { height:12px; border-radius:12px; background:linear-gradient(180deg,#0f1b3d,#28345c); margin:0 -8px -6px; position:relative; z-index:2;
      box-shadow: 0 6px 12px rgba(15,27,61,.25); }
    .bp { animation: print 1.1s cubic-bezier(.3,.7,.2,1); }
    @keyframes print { from { clip-path: inset(-80px -80px 100% -80px); transform: translateY(-60px); }
                       to { clip-path: inset(-80px -80px -80px -80px); transform: none; } }
    .bp-name { perspective: 600px; }
    .fl { display:inline-block; transform-origin: 50% 50%; animation: flap .55s cubic-bezier(.3,1.5,.5,1) both; }
    @keyframes flap { 0% { transform: rotateX(-95deg); opacity:0; color: var(--blue); } 60% { opacity:1; } 100% { transform:none; opacity:1; } }
    .stamp { position:absolute; right:30px; top:62px; border:3px solid currentColor; border-radius:12px; padding:.35rem .9rem .3rem;
      text-align:center; transform: rotate(-13deg); opacity:.85; animation: stamp .5s cubic-bezier(.2,1.6,.4,1) 1.15s both; z-index:1;
      outline: 1.5px dashed currentColor; outline-offset: -8px; }
    .stamp b { display:block; font-size:1.35rem; font-weight:800; letter-spacing:.14em; line-height:1.1; }
    .stamp small { font-size:.62rem; font-weight:700; letter-spacing:.2em; }
    .stamp.st-warn { animation: stamp .5s cubic-bezier(.2,1.6,.4,1) 1.15s both; }
    @keyframes stamp { 0% { opacity:0; transform: rotate(-13deg) scale(2.6); } 70% { opacity:.95; } 100% { opacity:.85; transform: rotate(-13deg) scale(1); } }
    .bp-meter i { animation: fill 1.2s ease-out 1s both; }
    @media (max-width: 860px) { .stamp { top:auto; bottom:90px; right:16px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# Model: arsitektur harus SAMA PERSIS dengan notebook training
# =====================================================================
def build_model(key, num_classes, img_size):
    import keras
    from keras import layers

    inputs = keras.Input((img_size, img_size, 3), name="image")
    if key == "cnn_scratch":
        blocks = [layers.Rescaling(1.0 / 255, name="rescale")]
        for i, f in enumerate([32, 64, 128, 256], start=1):
            for j in (1, 2):
                blocks += [layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"b{i}_conv{j}"),
                           layers.BatchNormalization(name=f"b{i}_bn{j}"),
                           layers.Activation("relu", name=f"b{i}_relu{j}")]
            if i < 4:
                blocks.append(layers.MaxPooling2D(name=f"b{i}_pool"))
        base = keras.Sequential(blocks, name="cnn_features")
        x, drop = base(inputs), 0.4
    else:
        fn = {
            "efficientnetv2b0": keras.applications.EfficientNetV2B0,
            "convnext_tiny": keras.applications.ConvNeXtTiny,
        }[key]
        base = fn(include_top=False, weights=None,
                  input_shape=(img_size, img_size, 3), include_preprocessing=True)
        x, drop = base(inputs, training=False), 0.3
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(drop, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="pred")(x)
    return keras.Model(inputs, outputs, name=key)


def load_weights_npz(model, path):
    """Muat bobot float16 (.npz) berdasarkan nama variabel."""
    data = np.load(path)
    # Cadangan: beberapa variabel (mis. layer scale ConvNeXt) diberi nomor otomatis
    # sehingga namanya bisa berbeda; cocokkan lewat nama layer + bentuk tensor.
    by_layer = {}
    for name in data.files:
        by_layer.setdefault(name.rsplit("/", 1)[0], []).append(name)
    used, missing = set(), []
    for v in model.weights:
        key = v.path if v.path in data.files else None
        if key is None:
            cands = [n for n in by_layer.get(v.path.rsplit("/", 1)[0], [])
                     if n not in used and n not in {w.path for w in model.weights}
                     and data[n].shape == tuple(v.shape)]
            key = cands[0] if len(cands) == 1 else None
        if key is None:
            missing.append(v.path)
            continue
        v.assign(data[key].astype(np.float32))
        used.add(key)
    if missing:
        raise ValueError(f"{len(missing)} bobot tidak ditemukan di {path.name}, contoh: {missing[:3]}")


@st.cache_data
def load_json(name):
    p = MODEL_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource(show_spinner="Memuat model…")
def load_model(key):
    meta = load_json("metadata.json")
    npz = MODEL_DIR / f"{key}.weights.npz"
    if npz.exists():
        model = build_model(key, len(meta["class_names"]), meta["img_size"])
        load_weights_npz(model, npz)
        return model
    keras_file = MODEL_DIR / f"{key}.keras"
    if keras_file.exists():
        import keras
        return keras.models.load_model(keras_file, compile=False)
    return None


def preprocess(img, img_size):
    import tensorflow as tf
    arr = np.asarray(img.convert("RGB"))
    x = tf.image.resize(arr, (img_size, img_size))      # sama dengan pipeline training
    return tf.cast(x, tf.float32)[None, ...]


def find_backbone(model):
    import keras
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("Backbone tidak ditemukan")


def grad_cam(model, x, class_idx):
    """Heatmap Grad-CAM dari feature map terakhir backbone."""
    import tensorflow as tf
    base = find_backbone(model)
    gap, pred = model.get_layer("gap"), model.get_layer("pred")
    with tf.GradientTape() as tape:
        feat = base(x, training=False)
        tape.watch(feat)
        score = pred(gap(feat))[:, class_idx]
    grads = tape.gradient(score, feat)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(feat * weights[:, None, None, :], axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def overlay(img, cam, alpha=0.45):
    img = img.convert("RGB")
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    colored = cm.jet(np.asarray(heat) / 255.0)[..., :3]
    out = (1 - alpha) * np.asarray(img) / 255.0 + alpha * colored
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def category_probs(prob, class_names):
    """Jumlahkan probabilitas kelas menjadi probabilitas kategori & peran."""
    cat, role = {}, {}
    for c, p in zip(class_names, prob):
        k, r = CATEGORY.get(c, ("Lainnya", "Lainnya"))
        cat[k] = cat.get(k, 0.0) + float(p)
        role[f"{k} · {r}"] = role.get(f"{k} · {r}", 0.0) + float(p)
    return cat, role


def perturb(img, blur=0.0, bright=1.0, fog=0.0, noise=0.0, scale=1.0, seed=0):
    """Simulasi kondisi kamera: jarak jauh, blur, kabut, gelap, noise sensor."""
    from PIL import ImageEnhance, ImageFilter
    out = img.convert("RGB")
    if scale < 1.0:   # pesawat tampak kecil di tengah langit (jarak jauh)
        w, h = out.size
        arr = np.asarray(out)
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]]).mean(0).astype(np.uint8)
        canvas = Image.new("RGB", (w, h), tuple(int(v) for v in border))
        small = out.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
        out = canvas
    if blur > 0:
        out = out.filter(ImageFilter.GaussianBlur(blur * max(out.size) / 500))
    if fog > 0:
        out = Image.blend(out, Image.new("RGB", out.size, (205, 210, 215)), fog)
    if bright < 1.0:
        out = ImageEnhance.Brightness(out).enhance(bright)
    if noise > 0:
        arr = np.asarray(out).astype(np.float32)
        arr += np.random.default_rng(seed).normal(0, noise, arr.shape)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


ROBUST_TESTS = {
    "Jarak jauh (pesawat makin kecil)": ("scale", [1.0, 0.7, 0.5, 0.35, 0.25, 0.15], "skala"),
    "Blur (kamera tidak fokus / bergerak)": ("blur", [0, 2, 4, 6, 8, 10], "radius"),
    "Kabut / hujan": ("fog", [0, 0.2, 0.4, 0.55, 0.7, 0.85], "kepekatan"),
    "Gelap (sore / malam)": ("bright", [1.0, 0.7, 0.5, 0.35, 0.2, 0.1], "kecerahan"),
    "Noise sensor (kamera murah / ISO tinggi)": ("noise", [0, 15, 30, 45, 60, 80], "sigma"),
}


def atc_chart(chart, **kw):
    """Tampilkan grafik Altair dengan tema terang (putih, biru, gradasi)."""
    f = "Poppins, Inter, sans-serif"
    styled = (chart.configure(background="transparent", font=f)
              .configure_axis(labelColor="#6b7392", titleColor="#0f1b3d", gridColor="#eef0f8", domainColor="#d5d8e8",
                              tickColor="#d5d8e8", labelFont=f, titleFont=f, titleFontWeight=600)
              .configure_legend(labelColor="#0f1b3d", titleColor="#0f1b3d", labelFont=f, titleFont=f)
              .configure_title(color="#0f1b3d", font=f, fontSize=16, fontWeight=700, anchor="start")
              .configure_view(stroke=None)
              .configure_range(category=MODEL_COLORS))
    st.altair_chart(styled, theme=None, **kw)


IATA = {"Airbus": "AIR", "ATR": "ATR", "Boeing": "BOE", "C130": "C13", "F16": "F16",
        "Grob": "GRB", "KAI": "KAI", "Sukhoi": "SKH"}


def flight_strip(label, conf, prob, class_names, source, elapsed=None):
    """Hasil prediksi dalam bentuk tiket/boarding pass."""
    cat, _ = category_probs(prob, class_names)
    kat, peran = CATEGORY.get(label, ("Lainnya", "-"))
    if conf >= 0.8:
        status, scls = "LOCKED", "st-lock"
    elif conf >= 0.5:
        status, scls = "TRACKING", "st-track"
    else:
        status, scls = "UNCERTAIN", "st-warn"
    ms = f"{elapsed:.0f} ms" if elapsed is not None else "-"
    code = IATA.get(label, label[:3].upper())
    flap = "".join(f'<span class="fl" style="animation-delay:{0.35 + i * 0.07:.2f}s">{ch if ch != " " else "&nbsp;"}</span>'
                   for i, ch in enumerate(label))
    stamp = (f'<div class="stamp {scls}"><b>{status}</b><small>SKYID · {conf:.0%}</small></div>')
    st.markdown(
        f'<div class="bp-head"><span>Tiket identifikasi · <b>{source}</b></span><span class="{scls}">● {status}</span></div>'
        f'<div class="bp-slot"></div><div class="bp"><div class="bp-main">{stamp}'
        f'<div class="bp-top"><span class="bp-chip{" mil" if kat == "Militer" else ""}">{kat}</span>'
        f'<span class="rt">IMG<i>✈</i>{code}</span></div>'
        f'<div class="bp-name">{flap}</div><div class="bp-sub">{peran}</div>'
        f'<div class="bp-fields">'
        f'<div class="bp-f"><small>Keyakinan</small><b>{conf:.1%}</b></div>'
        f'<div class="bp-f"><small>P({kat})</small><b>{cat.get(kat, 0):.1%}</b></div>'
        f'<div class="bp-f"><small>Kelas</small><b>{len(class_names)} jenis</b></div>'
        f'<div class="bp-f"><small>Waktu</small><b>{ms}</b></div></div>'
        f'<div class="bp-meter"><i style="width:{conf * 100:.1f}%"></i></div></div>'
        f'<div class="bp-stub"><div><small>Pesawat</small><b>{label}</b></div>'
        f'<div class="bp-route"><div><b>IMG</b><span>Foto</span></div><div class="bp-arc"><i>✈</i></div>'
        f'<div><b>{code}</b><span>{label}</span></div></div>'
        f'<div><small>Status</small><b class="{scls}">{status}</b><div class="bp-code"></div></div></div></div>',
        unsafe_allow_html=True)


def mini_strip(model_name, label, conf, correct=None, note=""):
    """Satu baris kartu per model."""
    kat, peran = CATEGORY.get(label, ("Lainnya", "-"))
    if correct is None:
        st_txt, scls = ("LOCKED", "st-lock") if conf >= 0.8 else (("TRACKING", "st-track") if conf >= 0.5
                                                               else ("UNCERTAIN", "st-warn"))
    else:
        st_txt, scls = ("✔ BENAR", "st-lock") if correct else ("✖ SALAH", "st-warn")
    return (f'<div class="mstrip" style="--c:{CAT_COLOR.get(kat, RADAR)}"><div class="bar"></div>'
            f'<div class="cell m">{model_name}</div>'
            f'<div class="cell a">{label}<span>{kat} · {peran}</span></div>'
            f'<div class="cell c">{conf:.1%}<div class="meter"><i style="width:{conf * 100:.1f}%"></i></div></div>'
            f'<div class="cell s {scls}">{st_txt}<span>{note}</span></div></div>')


def html_block(code, height):
    """Sematkan HTML beranimasi; pakai st.iframe di Streamlit baru, components.html di versi lama."""
    if hasattr(st, "iframe"):
        st.iframe(code, height=height)
    else:
        components.html(code, height=height)


def radar_hero(mode, test_acc):
    """Header beranimasi: judul muncul per kata, pesawat terbang masuk lalu melayang di atas globe yang berputar,
    satelit mengorbit di cincin, awan bergerak, angka akurasi menghitung naik, efek parallax mengikuti mouse."""
    acc = test_acc.split(" ")[0]
    acc_num = acc.rstrip("%") if acc.endswith("%") else "0"
    land = ('<path d="M-40 -30c18-14 46-12 54 4 6 12-12 18-6 32 5 12-14 22-28 14-12-7-6-22-18-28-10-5-12-14-2-22z"/>'
            '<path d="M32 38c14-6 34 0 38 14 3 12-10 26-24 28-14 1-24-10-22-22 1-8 2-16 8-20z"/>'
            '<path d="M44 -34c10-4 24 2 26 10s-10 12-18 10-14-16-8-20z"/>'
            '<path d="M-70 40c10-6 22-2 24 6 2 9-8 16-18 14-9-2-12-14-6-20z"/>'
            '<path d="M-10 -78c16-4 30 4 28 12-2 9-20 10-30 6-8-4-8-14 2-18z"/>')
    html_block(f"""
<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  *{{box-sizing:border-box}}
  html,body{{margin:0;background:transparent;overflow:hidden;color:#0f1b3d;font-family:'Poppins',Inter,sans-serif}}
  .wrap{{position:relative;height:460px;display:grid;grid-template-columns:1.05fr 1.1fr 0.95fr;gap:14px;align-items:center}}
  .chip{{display:inline-flex;gap:8px;align-items:center;font-size:13px;font-weight:600;color:#2323ff;background:#eef0ff;padding:7px 14px;border-radius:30px;
    opacity:0;animation:up .6s .1s forwards}}
  .chip b{{width:8px;height:8px;border-radius:50%;background:#16a34a;box-shadow:0 0 0 0 rgba(22,163,74,.6);animation:ping 1.6s infinite}}
  @keyframes ping{{70%{{box-shadow:0 0 0 8px rgba(22,163,74,0)}}100%{{box-shadow:0 0 0 0 rgba(22,163,74,0)}}}}
  h1{{font-size:clamp(40px,4.7vw,68px);line-height:1.03;font-weight:800;margin:18px 0 14px;letter-spacing:-.025em}}
  h1 .w{{display:inline-block;opacity:0;transform:translateY(40px) rotate(4deg);animation:up .7s cubic-bezier(.2,.8,.2,1) forwards}}
  h1 .g{{background:linear-gradient(90deg,#ff8a2c,#ec4899,#8b5cf6,#ff8a2c);background-size:300% 100%;-webkit-background-clip:text;color:transparent;
    animation:up .7s cubic-bezier(.2,.8,.2,1) forwards, flow 6s linear infinite}}
  @keyframes flow{{to{{background-position:300% 0}}}}
  @keyframes up{{to{{opacity:1;transform:none}}}}
  .lead{{font-size:14.5px;color:#6b7392;max-width:370px;line-height:1.6;opacity:0;animation:up .7s .75s forwards}}
  .pills{{display:flex;gap:10px;margin-top:22px;flex-wrap:wrap;opacity:0;animation:up .7s .9s forwards}}
  .pill{{font-size:13px;font-weight:600;padding:10px 16px;border-radius:10px;background:#2323ff;color:#fff;box-shadow:0 12px 24px rgba(35,35,255,.3)}}
  .pill.o{{background:#fff;color:#0f1b3d;box-shadow:0 0 0 1px #e6e8f3}}
  .brand{{margin-top:26px;font-weight:700;font-size:22px;opacity:0;animation:up .7s 1.05s forwards}}
  .brand i{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-left:7px;animation:hop 1.4s ease-in-out infinite}}
  .brand i:nth-child(2){{animation-delay:.15s}} .brand i:nth-child(3){{animation-delay:.3s}}
  @keyframes hop{{0%,60%,100%{{transform:none}}30%{{transform:translateY(-7px)}}}}

  .mid{{position:relative;height:460px}}
  .panel{{position:absolute;left:10%;right:10%;top:64px;bottom:0;border-radius:28px 28px 0 0;background:linear-gradient(180deg,#f4f2ff,#e9ecfe);overflow:hidden;
    opacity:0;animation:up .8s .2s forwards;transform:translateY(30px)}}
  .cloud{{position:absolute;height:22px;border-radius:22px;background:#fff;opacity:.9;filter:blur(.3px);animation:drift linear infinite}}
  .cloud:before,.cloud:after{{content:"";position:absolute;background:#fff;border-radius:50%}}
  .cloud:before{{width:26px;height:26px;left:10px;top:-13px}} .cloud:after{{width:34px;height:34px;left:28px;top:-19px}}
  @keyframes drift{{from{{transform:translateX(-140px)}}to{{transform:translateX(460px)}}}}
  svg.art{{position:absolute;inset:0;width:100%;height:100%;overflow:visible}}
  .layer{{transition:transform .25s ease-out}}
  .enter{{animation:enter 1.6s cubic-bezier(.15,.75,.25,1) .35s both}}
  @keyframes enter{{from{{transform:translate(-260px,170px) scale(.55);opacity:0}}to{{transform:none;opacity:1}}}}
  .float{{animation:fl 4s ease-in-out 2s infinite}} @keyframes fl{{0%,100%{{transform:translateY(0) rotate(0)}}50%{{transform:translateY(-12px) rotate(-1.5deg)}}}}
  .trail{{stroke-dasharray:14 10;animation:dash 1s linear infinite}} @keyframes dash{{to{{stroke-dashoffset:-24}}}}
  .globeIn{{transform-box:fill-box;transform-origin:center;animation:pop 1s cubic-bezier(.2,1.4,.4,1) .2s both}}
  @keyframes pop{{from{{transform:scale(.3);opacity:0}}to{{transform:none;opacity:1}}}}
  .spinLand{{animation:spin 14s linear infinite}} @keyframes spin{{from{{transform:translateX(0)}}to{{transform:translateX(-240px)}}}}
  .right{{opacity:0;animation:slide .9s cubic-bezier(.2,.8,.2,1) .6s forwards;transform:translateX(40px)}}
  @keyframes slide{{to{{opacity:1;transform:none}}}}
  .right h2{{font-size:clamp(22px,2.2vw,32px);font-weight:700;margin:0 0 6px;line-height:1.2}}
  .right p{{font-size:13px;color:#6b7392;margin:0 0 16px;line-height:1.5}}
  .card{{position:relative;background:#fff;border-radius:20px;padding:18px 20px 16px;box-shadow:0 26px 50px rgba(15,27,61,.12),0 0 0 1px #eef0f8;
    transition:transform .3s}}
  .card:hover{{transform:translateY(-6px) rotate(-1deg)}}
  .card:after{{content:"";position:absolute;left:24px;right:-14px;bottom:-14px;top:30px;border-radius:20px;background:#e4e7f4;z-index:-1}}
  .row{{display:flex;justify-content:space-between;align-items:center}}
  .tag{{background:#2323ff;color:#fff;font-size:12px;font-weight:600;padding:5px 12px;border-radius:4px}}
  .rt{{font-weight:700;font-size:14px}} .rt i{{color:#2323ff;font-style:normal;margin:0 5px;display:inline-block;animation:nudge 1.6s ease-in-out infinite}}
  @keyframes nudge{{50%{{transform:translateX(4px)}}}}
  .big{{font-weight:700;font-size:17px;margin:14px 0 8px}}
  .grid{{display:grid;grid-template-columns:1fr 1fr;gap:9px 14px;font-size:12.5px}} .grid small{{display:block;color:#6b7392;font-size:11px}} .grid b{{font-weight:600}}
  .cut{{border-top:2px dashed #d5d8e8;margin:14px -20px 12px;position:relative}}
  .cut:before,.cut:after{{content:"";position:absolute;top:-12px;width:22px;height:22px;border-radius:50%;background:#fff}}
  .cut:before{{left:-11px;box-shadow:inset -1px 0 0 #eef0f8}} .cut:after{{right:-11px;box-shadow:inset 1px 0 0 #eef0f8}}
  .codewrap{{position:relative;overflow:hidden}}
  .code{{height:46px;background:linear-gradient(90deg,#0f1b3d 50%,#ec4899 70%,#8b5cf6 85%,#2323ff);
    -webkit-mask:repeating-linear-gradient(90deg,#000 0 2px,transparent 2px 4px,#000 4px 5px,transparent 5px 8px,#000 8px 11px,transparent 11px 13px,#000 13px 14px,transparent 14px 17px);
            mask:repeating-linear-gradient(90deg,#000 0 2px,transparent 2px 4px,#000 4px 5px,transparent 5px 8px,#000 8px 11px,transparent 11px 13px,#000 13px 14px,transparent 14px 17px)}}
  .scan{{position:absolute;top:-4px;bottom:-4px;width:3px;background:#ff3d3d;box-shadow:0 0 10px 2px rgba(255,61,61,.7);animation:scan 2.4s ease-in-out infinite}}
  @keyframes scan{{0%,100%{{left:0}}50%{{left:calc(100% - 3px)}}}}
  .dot{{display:inline-block;width:7px;height:7px;border-radius:50%;background:#16a34a;margin-right:5px;animation:bl 1.4s steps(2,start) infinite}}
  @keyframes bl{{to{{visibility:hidden}}}}
  @media(max-width:900px){{.wrap{{grid-template-columns:1fr 1fr}} .mid{{display:none}}}}
</style></head><body>
<div class="wrap">
  <div class="left">
    <span class="chip"><b></b>Aircraft Recognition · Deep Learning</span>
    <h1><span class="w" style="animation-delay:.25s">SIAP</span> <span class="w" style="animation-delay:.37s">MENGENALI</span>
      <span class="w g" style="animation-delay:.5s">PESAWAT?</span></h1>
    <div class="lead">Unggah satu foto, SkyID langsung menebak jenis pesawatnya, sipil atau militer, lengkap dengan alasan visualnya.</div>
    <div class="pills"><span class="pill">Akurasi <span class="count" data-to="{acc_num}">0</span>%</span><span class="pill o">8 kelas · 3+1 model</span></div>
    <div class="brand">SkyID<i style="background:#8b5cf6"></i><i style="background:#2323ff"></i><i style="background:#ff6b2c"></i></div>
  </div>

  <div class="mid" id="mid">
    <div class="panel">
      <div class="cloud" style="width:70px;top:60px;animation-duration:19s"></div>
      <div class="cloud" style="width:54px;top:150px;animation-duration:26s;animation-delay:-9s;opacity:.7"></div>
      <div class="cloud" style="width:80px;top:300px;animation-duration:31s;animation-delay:-17s;opacity:.8"></div>
    </div>
    <svg class="art" viewBox="0 0 420 460">
      <defs>
        <radialGradient id="glb" cx="35%" cy="30%" r="80%"><stop offset="0" stop-color="#ffd1f0"/><stop offset=".35" stop-color="#ec4899"/>
          <stop offset=".7" stop-color="#8b5cf6"/><stop offset="1" stop-color="#3b82f6"/></radialGradient>
        <radialGradient id="shade" cx="70%" cy="75%" r="70%"><stop offset=".55" stop-color="#1e1b4b" stop-opacity="0"/><stop offset="1" stop-color="#1e1b4b" stop-opacity=".35"/></radialGradient>
        <linearGradient id="ring" x1="0" x2="1"><stop offset="0" stop-color="#8b5cf6"/><stop offset=".5" stop-color="#ec4899"/><stop offset="1" stop-color="#3b82f6"/></linearGradient>
        <linearGradient id="body" x1="0" x2="1"><stop offset="0" stop-color="#ffb347"/><stop offset=".45" stop-color="#ff6b2c"/>
          <stop offset=".8" stop-color="#ff3d71"/><stop offset="1" stop-color="#d946ef"/></linearGradient>
        <linearGradient id="shine" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".75"/><stop offset=".5" stop-color="#fff" stop-opacity="0"/></linearGradient>
        <linearGradient id="tail" x1="0" x2="1" y1="1" y2="0"><stop offset="0" stop-color="#ff6b2c"/><stop offset="1" stop-color="#16c47f"/></linearGradient>
        <linearGradient id="wing" x1="0" x2="1"><stop offset="0" stop-color="#ffd5b0"/><stop offset="1" stop-color="#cfd6ff"/></linearGradient>
        <linearGradient id="tr" x1="1" x2="0"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
        <clipPath id="gclip"><circle cx="210" cy="265" r="96"/></clipPath>
        <filter id="sh" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="14" stdDeviation="12" flood-color="#2a1a5e" flood-opacity=".25"/></filter>
        <path id="o1" d="M50 265 a160 44 0 1 0 320 0 a160 44 0 1 0 -320 0" transform="rotate(-12 210 265)"/>
        <path id="o2" d="M70 265 a140 34 0 1 0 280 0 a140 34 0 1 0 -280 0" transform="rotate(14 210 265)"/>
      </defs>
      <g class="layer" data-depth="6">
        <ellipse cx="210" cy="390" rx="90" ry="12" fill="#2a1a5e" opacity=".12"/>
        <g class="globeIn">
          <use href="#o1" fill="none" stroke="url(#ring)" stroke-width="10" opacity=".45"/>
          <use href="#o2" fill="none" stroke="url(#ring)" stroke-width="7" opacity=".35"/>
          <circle cx="210" cy="265" r="96" fill="url(#glb)" filter="url(#sh)"/>
          <g clip-path="url(#gclip)"><g class="spinLand"><g fill="#fff" opacity=".3">
            <g transform="translate(210 265)">{land}</g><g transform="translate(450 265)">{land}</g></g></g></g>
          <circle cx="210" cy="265" r="96" fill="url(#shade)"/>
          <circle cx="176" cy="226" r="24" fill="#fff" opacity=".2"/>
          <path d="M50 265 A160 44 0 0 0 370 265" fill="none" stroke="url(#ring)" stroke-width="10" transform="rotate(-12 210 265)" stroke-linecap="round"/>
          <path d="M70 265 A140 34 0 0 0 350 265" fill="none" stroke="url(#ring)" stroke-width="7" transform="rotate(14 210 265)" stroke-linecap="round" opacity=".9"/>
          <circle r="6" fill="#fff" stroke="#8b5cf6" stroke-width="3"><animateMotion dur="7s" repeatCount="indefinite"><mpath href="#o1"/></animateMotion></circle>
          <circle r="5" fill="#ff6b2c"><animateMotion dur="5s" repeatCount="indefinite" begin="-2s"><mpath href="#o2"/></animateMotion></circle>
        </g>
      </g>
      <g class="layer" data-depth="16"><g class="enter"><g class="float">
        <g transform="translate(26 74) rotate(-12 200 80) scale(.92)">
          <line class="trail" x1="400" y1="40" x2="560" y2="30" stroke="url(#tr)" stroke-width="4" stroke-linecap="round" opacity=".9"/>
          <line class="trail" x1="380" y1="102" x2="540" y2="96" stroke="url(#tr)" stroke-width="3" stroke-linecap="round" opacity=".8"/>
          <g filter="url(#sh)">
          <path d="M150 54 L250 54 L300 4 L276 4 Z" fill="url(#wing)" opacity=".9"/>
          <path d="M18 78 C18 60 46 50 84 50 L330 50 L372 8 L396 8 L370 74 C370 90 356 100 336 100 L84 100 C46 100 18 94 18 78 Z" fill="url(#body)"/>
          <path d="M330 50 L372 8 L396 8 L370 74 Z" fill="url(#tail)"/>
          <path d="M18 78 C18 60 46 50 84 50 L330 50 L340 66 L40 66 C28 66 20 72 18 78Z" fill="url(#shine)"/>
          <path d="M30 70 C34 62 46 58 60 58 L64 70 Z" fill="#1f2a4f"/>
          <line x1="96" y1="68" x2="320" y2="68" stroke="#3b1640" stroke-width="5" stroke-dasharray="5 6" opacity=".55"/>
          <path d="M150 88 L262 88 L196 168 L170 168 Z" fill="url(#wing)"/>
          <ellipse cx="200" cy="118" rx="30" ry="13" fill="#ff8a2c"/><ellipse cx="174" cy="118" rx="6" ry="11" fill="#3b1640" opacity=".7"/>
          <path d="M330 92 L380 92 L390 112 L350 112 Z" fill="#ffc9a8"/>
          <circle cx="388" cy="20" r="4" fill="#ff3d3d"><animate attributeName="opacity" values="1;.1;1" dur="1.1s" repeatCount="indefinite"/></circle>
          </g>
        </g>
      </g></g></g>
      <g class="layer" data-depth="3">
        <circle cx="70" cy="130" r="4" fill="#8b5cf6"><animate attributeName="r" values="3;6;3" dur="2.4s" repeatCount="indefinite"/></circle>
        <circle cx="360" cy="110" r="3" fill="#ff6b2c"><animate attributeName="r" values="2;5;2" dur="3s" repeatCount="indefinite"/></circle>
        <circle cx="366" cy="350" r="4" fill="#2323ff"><animate attributeName="r" values="3;6;3" dur="2.7s" repeatCount="indefinite"/></circle>
        <path id="arc" d="M120 420 Q210 368 300 420" fill="none" stroke="#3b3b4f" stroke-width="1.6" stroke-dasharray="3 5"/>
        <circle cx="120" cy="420" r="5" fill="#8b5cf6"/><circle cx="300" cy="420" r="5" fill="#8b5cf6"/>
        <text font-size="15" fill="#ff6b2c" text-anchor="middle" dy="5">✈<animateMotion dur="4s" repeatCount="indefinite" rotate="auto"><mpath href="#arc"/></animateMotion></text>
        <text x="120" y="444" text-anchor="middle" font-size="13" font-weight="700" fill="#0f1b3d">IMG</text>
        <text x="300" y="444" text-anchor="middle" font-size="13" font-weight="700" fill="#0f1b3d">SKYID</text>
      </g>
    </svg>
  </div>

  <div class="right">
    <h2>Kenali Pesawat dalam Sekejap</h2>
    <p>Pemantauan lalu lintas udara berbasis CNN, EfficientNetV2-B0, dan ConvNeXt-Tiny.</p>
    <div class="card">
      <div class="row"><span class="tag">Ensemble Pass</span><span class="rt">IMG<i>✈</i>ID</span></div>
      <div class="big">8 Jenis Pesawat</div>
      <div class="grid">
        <div><small>Akurasi uji</small><b>{acc}</b></div><div><small>Mode</small><b>{mode.split(" (")[0]}</b></div>
        <div><small>Dataset</small><b>4.520 foto</b></div><div><small>Kategori</small><b>Sipil · Militer</b></div>
        <div><small>Status</small><b><span class="dot"></span>Online</b></div><div><small>UTC</small><b id="clk">--:--:--</b></div>
      </div>
      <div class="cut"></div>
      <div class="codewrap"><div class="code"></div><div class="scan"></div></div>
    </div>
  </div>
</div>
<script>
const c=document.getElementById('clk');function t(){{c.textContent=new Date().toISOString().substring(11,19)+'Z';}}t();setInterval(t,1000);
document.querySelectorAll('.count').forEach(el=>{{const to=parseFloat(el.dataset.to)||0,t0=performance.now()+900,d=1600;
  function step(now){{const p=Math.min(Math.max((now-t0)/d,0),1),e=1-Math.pow(1-p,3);el.textContent=(to*e).toFixed(2);if(p<1)requestAnimationFrame(step);}}
  requestAnimationFrame(step);}});
const mid=document.getElementById('mid');
document.addEventListener('mousemove',e=>{{const r=mid.getBoundingClientRect(),x=(e.clientX-r.left)/r.width-.5,y=(e.clientY-r.top)/r.height-.5;
  document.querySelectorAll('.layer').forEach(l=>{{const d=+l.dataset.depth;l.style.transform=`translate(${{-x*d}}px,${{-y*d}}px)`;}});}});
</script>
</body></html>""", 472)


def track_status(conf):
    if conf >= 0.8:
        return "LOCKED"
    return "TRACKING" if conf >= 0.5 else "UNCERTAIN"


def target_lock(img, cam, label, conf):
    """Kotak bracket ala HUD di area yang paling diperhatikan model (dari Grad-CAM)."""
    from PIL import ImageDraw, ImageFont
    base = img.convert("RGB")
    W, H = base.size
    heat = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((W, H), Image.BILINEAR)) / 255.0
    ys, xs = np.where(heat >= 0.5)
    if len(xs) < 10:
        return base
    x0, x1 = np.percentile(xs, [2, 98]); y0, y1 = np.percentile(ys, [2, 98])
    px, py = 0.05 * W, 0.05 * H
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(W - 1, x1 + px)), int(min(H - 1, y1 + py))

    # gelapkan area di luar target supaya fokusnya "terkunci"
    dim = Image.eval(base, lambda v: int(v * 0.55))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rectangle([x0, y0, x1, y1], fill=255)
    out = Image.composite(base, dim, mask)

    d = ImageDraw.Draw(out)
    g = (255, 90, 40)
    lw = max(2, W // 220)
    L = int(0.22 * min(x1 - x0, y1 - y0))
    for cx, cy, sx, sy in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(cx, cy), (cx + sx * L, cy)], fill=g, width=lw)
        d.line([(cx, cy), (cx, cy + sy * L)], fill=g, width=lw)
    mx, my, r = (x0 + x1) // 2, (y0 + y1) // 2, max(6, W // 70)
    d.ellipse([mx - r, my - r, mx + r, my + r], outline=g, width=max(1, lw - 1))
    d.line([(mx - 2 * r, my), (mx - r, my)], fill=g, width=lw); d.line([(mx + r, my), (mx + 2 * r, my)], fill=g, width=lw)
    d.line([(mx, my - 2 * r), (mx, my - r)], fill=g, width=lw); d.line([(mx, my + r), (mx, my + 2 * r)], fill=g, width=lw)
    try:
        font = ImageFont.load_default(size=max(12, W // 38))
    except TypeError:
        font = ImageFont.load_default()
    text = f" TARGET LOCK · {label.upper()} · {conf:.0%} "
    tb = d.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx, ty = x0, y0 - th - 2 * lw - 6
    if ty < 0:
        ty = y1 + lw + 4
    d.rectangle([tx, ty, tx + tw + 8, ty + th + 8], fill=(255, 255, 255), outline=g, width=1)
    d.text((tx + 4, ty + 2), text, fill=g, font=font)
    return out


def list_examples():
    return sorted(EXAMPLE_DIR.glob("*.jpg")) if EXAMPLE_DIR.exists() else []


def image_input(key, allow_camera=False, hint="Upload foto pesawat (JPG/PNG)."):
    """Sumber gambar: upload, kamera, atau contoh dataset bawaan. Mengembalikan (gambar, id_sumber)."""
    examples = list_examples()
    opts = ["Upload file"] + (["Kamera"] if allow_camera else []) + (["Contoh dataset"] if examples else [])
    src = st.radio("Sumber gambar", opts, horizontal=True, label_visibility="collapsed", key=f"{key}_src")
    if src == "Contoh dataset":
        names = [p.stem for p in examples]
        thumbs = st.columns(len(examples))
        for col, p in zip(thumbs, examples):
            col.image(str(p), caption=p.stem, width="stretch")
        pick = st.radio("Pilih contoh", names, horizontal=True, key=f"{key}_ex")
        p = examples[names.index(pick)]
        st.caption("Foto contoh dari Aircraft Image Dataset (Mendeley Data, CC BY 4.0).")
        return Image.open(p), f"contoh:{p.stem}"
    f = (st.camera_input("Ambil foto", key=f"{key}_cam") if src == "Kamera"
         else st.file_uploader("Upload foto pesawat", type=["jpg", "jpeg", "png", "bmp", "webp"], key=f"{key}_up"))
    if f is None:
        st.info(hint)
        return None, None
    return Image.open(f), f"{src.lower()}:{getattr(f, 'file_id', None) or f.name}"


# =====================================================================
# Data, header, dan bar kontrol
# =====================================================================
meta = load_json("metadata.json")
metrics = load_json("metrics.json")

_best = max(metrics, key=lambda r: r["accuracy"]) if metrics else None
radar_hero(st.session_state.get("model_choice", ENSEMBLE),
           f'{_best["accuracy"]:.2%} ({_best["model"].split(" (")[0]})' if _best else "-")

with st.container(key="ctrl"):
    c1, c2, c3, c4 = st.columns([3.3, 1, 1, 1.4], vertical_alignment="center")
    choice = c1.radio("Model yang dipakai", list(MODEL_LABELS.values()) + [ENSEMBLE], index=3, horizontal=True,
                      key="model_choice",
                      help="Ensemble = rata-rata probabilitas EfficientNetV2-B0 dan ConvNeXt-Tiny. "
                           "CNN from scratch adalah model baseline.")
    show_cam = c2.toggle("Grad-CAM", value=True, help="Heatmap bagian gambar yang paling memengaruhi prediksi.")
    lock_on = c3.toggle("Target lock", value=True,
                        help="Kotak penanda di area yang paling diperhatikan model (dihitung dari Grad-CAM).")
    top_k = c4.slider("Jumlah kelas teratas", 3, 8, 3)

if meta is None:
    st.error("File `models/metadata.json` tidak ditemukan. Salin isi folder `models/` hasil training ke repo ini.")
    st.stop()

CLASS_NAMES = meta["class_names"]
IMG_SIZE = meta["img_size"]

tab_pred, tab_log, tab_vs, tab_rob, tab_cmp, tab_data = st.tabs(
    ["Prediksi", "Log Pemantauan", "Bandingkan Model", "Uji Ketahanan", "Evaluasi Model", "Dataset"])
if "log" not in st.session_state:
    st.session_state["log"] = []


def predict_probs(keys, x):
    """Probabilitas tiap model (dict key -> array)."""
    out = {}
    for k in keys:
        m = load_model(k)
        if m is None:
            st.error(f"File bobot `{k}` tidak ditemukan di folder `models/`.")
            st.stop()
        out[k] = m(x, training=False).numpy()[0]
    return out

# =====================================================================
# Tab 1: Prediksi
# =====================================================================
with tab_pred:
    img, src_id = image_input("pred", allow_camera=True,
                              hint="Upload foto pesawat (JPG/PNG), ambil dari kamera, atau pilih **Contoh dataset**. "
                                   "Tips: pesawat terlihat utuh dan cukup besar di foto.")
    if img is not None:
        keys = ENSEMBLE_KEYS if choice == ENSEMBLE else [k for k, v in MODEL_LABELS.items() if v == choice]
        models = {k: load_model(k) for k in keys}
        if any(m is None for m in models.values()):
            st.error("File bobot model tidak ditemukan di folder `models/`.")
            st.stop()

        x = preprocess(img, IMG_SIZE)
        t0 = time.perf_counter()
        probs = {k: m(x, training=False).numpy()[0] for k, m in models.items()}
        elapsed = (time.perf_counter() - t0) * 1000
        prob = np.mean(list(probs.values()), axis=0)
        idx = int(prob.argmax())
        label, conf = CLASS_NAMES[idx], float(prob[idx])

        flight_strip(label, conf, prob, CLASS_NAMES, choice, elapsed)

        # log pemantauan (sekali per gambar + model)
        sig = (src_id, choice)
        if st.session_state.get("last_sig") != sig:
            kat, peran = CATEGORY.get(label, ("Lainnya", "-"))
            st.session_state["log"].append({
                "Waktu (UTC)": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "Sumber": src_id.split(":", 1)[0], "Pesawat": label, "Kategori": kat, "Peran": peran,
                "Keyakinan": conf, "Status": track_status(conf), "Model": choice})
            st.session_state["last_sig"] = sig

        cams = {}
        if show_cam or lock_on:
            for k, m in models.items():
                try:
                    cams[k] = grad_cam(m, x, idx)
                except Exception as e:  # Grad-CAM gagal tidak boleh menggagalkan prediksi
                    cams[k] = e
        lock_key = "convnext_tiny" if "convnext_tiny" in cams else next(iter(cams), None)

        col_img, col_res = st.columns([1, 1], gap="large")
        with col_img:
            if lock_on and lock_key and not isinstance(cams[lock_key], Exception):
                st.image(target_lock(img, cams[lock_key], label, conf),
                         caption=f"Target lock · fokus {MODEL_LABELS[lock_key]}", width="stretch")
            else:
                st.image(img, caption="Gambar input", width="stretch")
        with col_res:
            if conf < 0.5:
                st.warning("Keyakinan rendah. Mungkin foto kurang jelas atau bukan salah satu dari 8 kelas.")
            st.markdown(f'<div class="info-line">{CLASS_INFO.get(label, "")}</div>', unsafe_allow_html=True)

            order = np.argsort(prob)[::-1][:top_k]
            chart_df = pd.DataFrame({"Kelas": [CLASS_NAMES[i] for i in order],
                                     "Probabilitas": [float(prob[i]) for i in order]})
            chart = (alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4)
                     .encode(x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                             y=alt.Y("Kelas:N", sort="-x", title=None),
                             color=alt.condition(alt.datum.Kelas == label, alt.value(RADAR), alt.value(RADAR_DIM)),
                             tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")])
                     .properties(height=40 * len(order) + 20))
            atc_chart(chart, width="stretch")

            if choice == ENSEMBLE:
                rows = [{"Model": MODEL_LABELS[k], "Prediksi": CLASS_NAMES[int(p.argmax())],
                         "Keyakinan": f"{p.max():.1%}"} for k, p in probs.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if show_cam:
            st.subheader("Grad-CAM: bagian yang diperhatikan model")
            cam_cols = st.columns(len(models))
            for col, k in zip(cam_cols, models):
                with col:
                    if isinstance(cams.get(k), Exception) or k not in cams:
                        st.caption(f"Grad-CAM tidak tersedia untuk {MODEL_LABELS[k]}: {cams.get(k)}")
                    else:
                        st.image(overlay(img, cams[k]), caption=f"{MODEL_LABELS[k]} → kelas '{label}'",
                                 width="stretch")
            st.caption("Merah = area paling berpengaruh. Model yang baik fokus ke badan, ekor, atau mesin pesawat, "
                       "bukan ke langit atau landasan.")

# =====================================================================
# Tab: Log pemantauan
# =====================================================================
with tab_log:
    log = st.session_state["log"]
    st.markdown("Setiap prediksi di tab **Prediksi** tercatat di sini, seperti log menara kontrol. "
                "Log hanya tersimpan selama sesi browser ini.")
    if not log:
        st.info("Belum ada pesawat terdeteksi. Lakukan prediksi di tab Prediksi.")
    else:
        df_log = pd.DataFrame(log)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total terdeteksi", len(df_log))
        m2.metric("Sipil", int((df_log["Kategori"] == "Sipil").sum()))
        m3.metric("Militer", int((df_log["Kategori"] == "Militer").sum()))
        m4.metric("Rata² yakin", f"{df_log['Keyakinan'].mean():.1%}")
        m5.metric("Uncertain", int((df_log["Status"] == "UNCERTAIN").sum()))

        st.markdown('<div class="board-head"><span></span><span>WAKTU · MODEL</span><span>AIRCRAFT</span>'
                    '<span>CONFIDENCE</span><span>STATUS</span></div>', unsafe_allow_html=True)
        st.markdown("".join(
            mini_strip(f"{r['Waktu (UTC)']}Z · {r['Model'].split(' (')[0]}", r["Pesawat"], r["Keyakinan"],
                       note=r["Sumber"].upper())
            for r in reversed(log[-12:])), unsafe_allow_html=True)
        if len(log) > 12:
            st.caption(f"Menampilkan 12 entri terbaru dari {len(log)}. Semua entri ada di file CSV.")

        dist = df_log.groupby(["Pesawat", "Kategori"]).size().reset_index(name="Jumlah")
        atc_chart(alt.Chart(dist).mark_bar().encode(
            x=alt.X("Jumlah:Q", axis=alt.Axis(tickMinStep=1)), y=alt.Y("Pesawat:N", sort="-x", title=None),
            color=alt.Color("Kategori:N", scale=alt.Scale(domain=list(CAT_COLOR), range=list(CAT_COLOR.values()))),
            tooltip=["Pesawat", "Kategori", "Jumlah"]).properties(title="Pesawat terdeteksi", height=220),
            width="stretch")
        c1, c2 = st.columns([1, 1])
        c1.download_button("⬇ Unduh log (CSV)", df_log.to_csv(index=False).encode(),
                           file_name="log_pemantauan_skyid.csv", mime="text/csv")
        if c2.button("Hapus log"):
            st.session_state["log"] = []
            st.session_state.pop("last_sig", None)
            st.rerun()

# =====================================================================
# Tab: Bandingkan semua model pada satu foto
# =====================================================================
with tab_vs:
    st.markdown("Upload **satu foto**, lalu lihat bagaimana **ketiga model dan ensemble** menebaknya secara berdampingan.")
    vs_img, _ = image_input("vs", hint="Coba foto yang sulit, misalnya Airbus vs Boeing, "
                                       "untuk melihat model mana yang paling yakin.")
    if vs_img is not None:
        x_vs = preprocess(vs_img, IMG_SIZE)
        all_keys = list(MODEL_LABELS)
        p_all = predict_probs(all_keys, x_vs)
        p_all_named = {MODEL_LABELS[k]: p for k, p in p_all.items()}
        p_all_named[ENSEMBLE] = np.mean([p_all[k] for k in ENSEMBLE_KEYS], axis=0)

        top_preds = {name: CLASS_NAMES[int(p.argmax())] for name, p in p_all_named.items()}
        n_agree = len(set(top_preds.values()))

        c_img, c_sum = st.columns([1, 2], gap="large")
        with c_img:
            st.image(vs_img, caption="Gambar input", width="stretch")
        with c_sum:
            if n_agree == 1:
                st.success(f"✔ Semua model sepakat: **{next(iter(top_preds.values()))}**")
            else:
                st.warning("⚠️ Model **tidak sepakat**. Foto ini termasuk sulit. Lihat detail tiap model di bawah.")
            cats = {name: max(category_probs(p, CLASS_NAMES)[0].items(), key=lambda t: t[1])[0]
                    for name, p in p_all_named.items()}
            if len(set(cats.values())) == 1:
                st.caption(f"Kategori menurut semua model: **{next(iter(cats.values()))}**")
            classes_show = sorted({CLASS_NAMES[i] for p in p_all_named.values()
                                   for i in np.argsort(p)[::-1][:3]}, key=CLASS_NAMES.index)
            vs_df = pd.DataFrame([{"Model": name, "Kelas": c, "Probabilitas": float(p[CLASS_NAMES.index(c)])}
                                  for name, p in p_all_named.items() for c in classes_show])
            atc_chart(
                alt.Chart(vs_df).mark_bar().encode(
                    x=alt.X("Kelas:N", title=None, sort=classes_show, axis=alt.Axis(labelAngle=0)), xOffset="Model:N",
                    y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["Model", "Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")],
                ).properties(height=300, title="Probabilitas kelas teratas per model"),
                width="stretch")

        st.subheader("Papan model")
        st.markdown('<div class="board-head"><span></span><span>MODEL</span><span>AIRCRAFT</span>'
                    '<span>CONFIDENCE</span><span>STATUS</span></div>', unsafe_allow_html=True)
        st.markdown("".join(
            mini_strip(name, CLASS_NAMES[int(p.argmax())], float(p.max()),
                       note=f"#2 {CLASS_NAMES[int(np.argsort(p)[-2])]} {np.sort(p)[-2]:.0%}")
            for name, p in p_all_named.items()), unsafe_allow_html=True)

        if show_cam:
            st.subheader("Grad-CAM tiap model")
            st.caption("Setiap heatmap dihitung untuk kelas yang ditebak model itu sendiri.")
            cam_cols = st.columns(len(all_keys))
            for col, k in zip(cam_cols, all_keys):
                with col:
                    i = int(p_all[k].argmax())
                    try:
                        st.image(overlay(vs_img, grad_cam(load_model(k), x_vs, i)),
                                 caption=f"{MODEL_LABELS[k]} → {CLASS_NAMES[i]}", width="stretch")
                    except Exception as e:
                        st.caption(f"Grad-CAM tidak tersedia: {e}")

# =====================================================================
# Tab: Uji ketahanan kondisi kamera
# =====================================================================
with tab_rob:
    st.markdown(
        "Kamera pemantau di bandara tidak selalu menghasilkan foto jernih. Ada pesawat yang jauh, kabut, "
        "malam hari, dan kamera bergetar. Di tab ini kamu bisa **merusak foto secara sengaja** dan melihat "
        "**model mana yang tetap benar**.")
    rob_img, _ = image_input("rob", hint="Pilih foto yang jernih dulu, lalu geser slider gangguan di bawah.")
    if rob_img is not None:
        rob_img = rob_img.convert("RGB")
        rob_img.thumbnail((800, 800))
        all_keys = list(MODEL_LABELS)

        def predict_named(im):
            p = predict_probs(all_keys, preprocess(im, IMG_SIZE))
            named = {MODEL_LABELS[k]: v for k, v in p.items()}
            named[ENSEMBLE] = np.mean([p[k] for k in ENSEMBLE_KEYS], axis=0)
            return named

        base_named = predict_named(rob_img)
        ref_guess = CLASS_NAMES[int(base_named[ENSEMBLE].argmax())]
        true_cls = st.selectbox("Kelas sebenarnya dari foto ini", CLASS_NAMES, index=CLASS_NAMES.index(ref_guess),
                                help="Default: tebakan ensemble pada foto asli. Ganti kalau kamu tahu jenis aslinya.")
        ti = CLASS_NAMES.index(true_cls)

        st.subheader("Simulasi manual")
        s1, s2, s3, s4, s5 = st.columns(5)
        scale = s1.slider("Jarak (skala)", 0.15, 1.0, 1.0, 0.05, help="1.0 = asli; makin kecil = pesawat makin jauh")
        blur = s2.slider("Blur", 0.0, 10.0, 0.0, 0.5)
        fog = s3.slider("Kabut", 0.0, 0.9, 0.0, 0.05)
        bright = s4.slider("Kecerahan", 0.1, 1.0, 1.0, 0.05, help="1.0 = asli; makin kecil = makin gelap")
        noise = s5.slider("Noise", 0, 80, 0, 5)
        pert = perturb(rob_img, blur=blur, bright=bright, fog=fog, noise=noise, scale=scale)
        pert_named = predict_named(pert)

        ci1, ci2 = st.columns(2)
        ci1.image(rob_img, caption="Foto asli", width="stretch")
        ci2.image(pert, caption="Setelah diberi gangguan", width="stretch")

        st.markdown('<div class="board-head"><span></span><span>MODEL</span><span>AIRCRAFT</span>'
                    '<span>CONFIDENCE</span><span>STATUS</span></div>', unsafe_allow_html=True)
        st.markdown("".join(
            mini_strip(name, CLASS_NAMES[int(p.argmax())], float(p.max()), correct=int(p.argmax()) == ti,
                       note=f"P({true_cls}) {(p[ti] - base_named[name][ti]) * 100:+.1f} poin")
            for name, p in pert_named.items()), unsafe_allow_html=True)

        st.subheader("Kurva ketahanan")
        test_name = st.selectbox("Jenis gangguan", list(ROBUST_TESTS))
        if st.button("Jalankan uji 6 tingkat", type="primary"):
            param, levels, unit = ROBUST_TESTS[test_name]
            rows = []
            prog = st.progress(0.0, text="Menguji…")
            for n, lv in enumerate(levels):
                named = predict_named(perturb(rob_img, **{param: lv}))
                for name, p in named.items():
                    rows.append({"Tingkat": n, "Nilai": f"{unit} {lv}", "Model": name,
                                 "Probabilitas benar": float(p[ti]), "Benar": int(p.argmax()) == ti,
                                 "Tebakan": CLASS_NAMES[int(p.argmax())]})
                prog.progress((n + 1) / len(levels), text=f"Tingkat {n}/{len(levels) - 1}")
            prog.empty()
            curve = pd.DataFrame(rows)
            st.session_state["rob_curve"] = (test_name, true_cls, curve)

        if "rob_curve" in st.session_state:
            tname, tcls, curve = st.session_state["rob_curve"]
            base = alt.Chart(curve).encode(
                x=alt.X("Tingkat:O", title=f"Tingkat gangguan — {tname}", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Probabilitas benar:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                        title=f"Probabilitas '{tcls}'"),
                color="Model:N",
                tooltip=["Model", "Nilai", "Tebakan", alt.Tooltip("Probabilitas benar:Q", format=".1%")])
            atc_chart(
                (base.mark_line(point=False)
                 + base.mark_point(filled=True, size=90).encode(
                     shape=alt.Shape("Benar:N", scale=alt.Scale(domain=[True, False], range=["circle", "cross"]),
                                     legend=alt.Legend(title="Benar?")))
                 ).properties(height=340), width="stretch")
            summary = []
            for name, g in curve.groupby("Model", sort=False):
                g = g.sort_values("Tingkat")
                wrong = g[~g["Benar"]]
                first_wrong = int(wrong["Tingkat"].min()) if len(wrong) else None
                summary.append({"Model": name,
                                "Benar di": f"{int(g['Benar'].sum())}/{len(g)} tingkat",
                                "Mulai salah di": "tidak pernah ✅" if first_wrong is None
                                else f"tingkat {first_wrong} ({g.loc[g['Tingkat'] == first_wrong, 'Nilai'].iloc[0]})",
                                "Prob. di tingkat terberat": f"{g['Probabilitas benar'].iloc[-1]:.1%}"})
            st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
            st.caption("Lingkaran = tebakan benar, silang = salah. Model yang garisnya turun paling lambat "
                       "adalah yang paling tahan terhadap gangguan tersebut.")

# =====================================================================
# Tab: Evaluasi model (hasil test set)
# =====================================================================
with tab_cmp:
    if not metrics:
        st.info("`models/metrics.json` belum ada.")
    else:
        best = max(metrics, key=lambda r: r["f1_macro"])
        cols = st.columns(len(metrics))
        for col, r in zip(cols, metrics):
            col.metric(r["model"], f"{r['accuracy']:.2%}", help="Akurasi test set")
            col.caption(f"F1 macro {r['f1_macro']:.4f}")
        st.success(f"Model terbaik berdasarkan F1 macro: **{best['model']}**")

        table = pd.DataFrame([{
            "Model": r["model"],
            "Accuracy": r["accuracy"], "Precision": r["precision_macro"],
            "Recall": r["recall_macro"], "F1 (macro)": r["f1_macro"],
            "Parameter": f'{r["params"]:,}' if r.get("params") else "–", "Ukuran (MB)": r.get("size_mb"),
        } for r in metrics])
        st.dataframe(table.style.format({
            "Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1 (macro)": "{:.4f}",
            "Ukuran (MB)": "{:.1f}",
        }), hide_index=True, width="stretch")

        st.subheader("F1-score per kelas")
        f1_df = pd.DataFrame([{"Model": r["model"], "Kelas": c, "F1": v}
                              for r in metrics for c, v in r["f1_per_class"].items()])
        atc_chart(
            alt.Chart(f1_df).mark_bar().encode(
                x=alt.X("Kelas:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N",
                y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1])), color="Model:N",
                tooltip=["Model", "Kelas", alt.Tooltip("F1:Q", format=".3f")]).properties(height=320),
            width="stretch")

        st.subheader("Confusion matrix")
        pick = st.selectbox("Pilih model", [r["model"] for r in metrics])
        r = next(r for r in metrics if r["model"] == pick)
        cm_df = pd.DataFrame(r["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES)
        cm_long = cm_df.reset_index(names="Aktual").melt(id_vars="Aktual", var_name="Prediksi", value_name="Jumlah")
        base = alt.Chart(cm_long).encode(x=alt.X("Prediksi:N", sort=CLASS_NAMES, axis=alt.Axis(labelAngle=0)),
                                         y=alt.Y("Aktual:N", sort=CLASS_NAMES))
        atc_chart((base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#f3f4fb", RADAR])))
                         + base.mark_text(font="Montserrat, sans-serif", fontSize=13).encode(
                             text="Jumlah:Q",
                             color=alt.condition(alt.datum.Jumlah > 40, alt.value("#ffffff"), alt.value("#0f1b3d")))).properties(height=380),
                        width="stretch")

        for title, fname in [("Kurva training CNN from scratch", "history_cnn_scratch.png"),
                             ("Kurva training EfficientNetV2-B0", "history_efficientnetv2b0.png"),
                             ("Kurva training ConvNeXt-Tiny", "history_convnext_tiny.png"),
                             ("Contoh salah prediksi", "misclassified.png")]:
            if (ASSET_DIR / fname).exists():
                with st.expander(title):
                    st.image(str(ASSET_DIR / fname), width="stretch")

# =====================================================================
# Tab 3: Dataset
# =====================================================================
with tab_data:
    st.markdown(
        "**Aircraft Image Dataset**: Rachmat Dwi Putra & Aditya Firman Ihsan (Telkom University), "
        "Mendeley Data v1, 2025. DOI [10.17632/mdmczsr5fy.1](https://data.mendeley.com/datasets/mdmczsr5fy). "
        "Lisensi CC BY 4.0."
    )
    c1, c2 = st.columns(2)
    with c1:
        counts = pd.DataFrame(list(meta["class_counts"].items()), columns=["Kelas", "Jumlah"])
        st.metric("Total gambar", f"{counts['Jumlah'].sum():,}")
        atc_chart(alt.Chart(counts).mark_bar(color=RADAR).encode(
            x=alt.X("Kelas:N", sort="-y", title=None), y="Jumlah:Q", tooltip=["Kelas", "Jumlah"]),
            width="stretch")
    with c2:
        s = meta["split"]
        st.markdown(f"**Split data** (stratified): train {s['train']:,} · validation {s['val']:,} · test {s['test']:,}")
        st.dataframe(pd.DataFrame([{"Kelas": k, "Kategori": CATEGORY[k][0], "Peran": CATEGORY[k][1],
                                    "Keterangan": v} for k, v in CLASS_INFO.items()
                                   if k in CLASS_NAMES]), hide_index=True, width="stretch")
    if (ASSET_DIR / "samples.png").exists():
        st.image(str(ASSET_DIR / "samples.png"), caption="Contoh gambar tiap kelas", width="stretch")

st.divider()
st.caption("SkyID · Dataset: Aircraft Image Dataset (Mendeley Data, CC BY 4.0) · Final Exam Machine Learning 2026")
