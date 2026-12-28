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
CAT_COLOR = {"Sipil": "#38bdf8", "Militer": "#ffb000"}
RADAR = "#39ff88"          # warna utama tema radar ATC
RADAR_DIM = "#1d5c41"
MODEL_COLORS = ["#39ff88", "#ffb000", "#38bdf8", "#f472b6"]

st.set_page_config(page_title="SkyID — Klasifikasi Pesawat", page_icon="✈️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
    :root { --g:#39ff88; --g-dim:#1aa865; --amber:#ffb000; --cyan:#38bdf8; --bg:#040a08;
            --panel:rgba(8,22,16,.88); --line:rgba(57,255,136,.20); --txt:#c9f7dd; }

    /* ---------- latar: layar radar + garis grid + scanline ---------- */
    .stApp {
      background:
        radial-gradient(ellipse 80% 60% at 50% -10%, rgba(57,255,136,.10), transparent 60%),
        linear-gradient(rgba(57,255,136,.035) 1px, transparent 1px) 0 0 / 44px 44px,
        linear-gradient(90deg, rgba(57,255,136,.035) 1px, transparent 1px) 0 0 / 44px 44px,
        var(--bg);
      color: var(--txt);
    }
    .stApp::before {
      content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 999;
      background: repeating-linear-gradient(0deg, rgba(0,0,0,.16) 0 1px, transparent 1px 3px);
      mix-blend-mode: multiply;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.6rem; max-width: 1280px; }

    /* ---------- tipografi instrumen ---------- */
    html, body, .stApp, .stMarkdown, p, li, label, input, textarea, [data-testid="stCaptionContainer"] {
      font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
    }
    h1, h2, h3, h4 {
      font-family: 'Share Tech Mono', monospace !important; color: var(--g) !important;
      letter-spacing: .06em; text-transform: uppercase; text-shadow: 0 0 10px rgba(57,255,136,.35);
    }
    h2::before, h3::before { content: "▍"; color: var(--g); margin-right: .35rem; }
    a { color: var(--cyan) !important; }

    /* ---------- tab seperti tombol panel kontrol ---------- */
    [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--line); }
    [data-baseweb="tab"] {
      font-family: 'Share Tech Mono', monospace !important; text-transform: uppercase; letter-spacing: .1em;
      background: rgba(57,255,136,.04); border: 1px solid var(--line); border-bottom: none;
      padding: .45rem .9rem !important; color: #7fcfa4 !important;
    }
    [data-baseweb="tab"][aria-selected="true"] { color: var(--g) !important; background: rgba(57,255,136,.12);
      text-shadow: 0 0 8px rgba(57,255,136,.6); }
    [data-baseweb="tab-highlight"] { background-color: var(--g) !important; box-shadow: 0 0 10px var(--g); }

    /* ---------- panel / kartu ---------- */
    [data-testid="stMetric"] {
      background: var(--panel); border: 1px solid var(--line); border-left: 3px solid var(--g);
      padding: .7rem .9rem; border-radius: 2px;
    }
    [data-testid="stMetricLabel"] p { font-size: .72rem !important; letter-spacing: .12em; text-transform: uppercase; opacity: .75; }
    [data-testid="stMetricValue"] { font-family: 'Share Tech Mono', monospace !important; color: var(--g);
      text-shadow: 0 0 10px rgba(57,255,136,.45); }
    [data-testid="stFileUploaderDropzone"] { background: rgba(57,255,136,.05); border: 1px dashed var(--g-dim); border-radius: 2px; }
    [data-testid="stImage"] img { border: 1px solid var(--line); box-shadow: 0 0 0 4px rgba(57,255,136,.04); }
    [data-testid="stImageCaption"], [data-testid="caption"] { font-family: 'Share Tech Mono', monospace !important;
      letter-spacing: .08em; text-transform: uppercase; color: #7fcfa4 !important; }
    [data-testid="stDataFrame"], [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 2px; }
    [data-testid="stAlert"] { border-radius: 2px; font-family: 'IBM Plex Mono', monospace; }
    .stButton button, .stDownloadButton button {
      font-family: 'Share Tech Mono', monospace !important; text-transform: uppercase; letter-spacing: .12em;
      background: transparent !important; border: 1px solid var(--g) !important; color: var(--g) !important; border-radius: 2px;
    }
    .stButton button:hover { background: rgba(57,255,136,.15) !important; box-shadow: 0 0 14px rgba(57,255,136,.35); }
    [data-testid="stSlider"] [role="slider"] { background: var(--g); box-shadow: 0 0 10px var(--g); }

    /* ---------- sidebar = panel kontrol ---------- */
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #06140e, #030806);
      border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] h2 { font-size: 1.05rem !important; }

    /* ---------- flight strip (hasil prediksi) ---------- */
    .strip { display: grid; grid-template-columns: 9px 1.15fr 1.35fr 1.25fr .95fr; margin: .2rem 0 .8rem;
      border: 1px solid var(--line); background: linear-gradient(90deg, rgba(57,255,136,.10), var(--panel) 45%);
      font-family: 'Share Tech Mono', monospace; animation: slidein .45s ease-out; }
    .strip .bar { background: var(--c); box-shadow: 0 0 14px var(--c); }
    .strip .cell { padding: .6rem .85rem; border-left: 1px dashed var(--line); min-width: 0; }
    .strip .k { font-size: .66rem; letter-spacing: .16em; opacity: .6; text-transform: uppercase; }
    .strip .v { font-size: 1.15rem; color: #eafff3; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .strip .big { font-size: 2rem; line-height: 1.1; color: var(--g); text-shadow: 0 0 14px rgba(57,255,136,.7); }
    .strip .sub { font-size: .78rem; opacity: .7; }
    .meter { height: 7px; background: #0b2a1d; margin-top: .4rem; position: relative; overflow: hidden; }
    .meter > i { position: absolute; inset: 0 auto 0 0; background: var(--g); box-shadow: 0 0 10px var(--g);
      animation: fill .9s ease-out; }
    .st-lock { color: var(--g) !important; } .st-track { color: var(--cyan) !important; }
    .st-warn { color: var(--amber) !important; animation: blink 1s steps(2, start) infinite; }
    .strip-head { font-family: 'Share Tech Mono', monospace; font-size: .7rem; letter-spacing: .2em;
      color: #7fcfa4; display: flex; justify-content: space-between; margin-top: .4rem; }
    .info-line { font-family: 'IBM Plex Mono', monospace; font-size: .85rem; color: #9fe6bf;
      border-left: 2px solid var(--line); padding: .2rem .7rem; margin: .3rem 0 .8rem; }
    .mstrip { display: grid; grid-template-columns: 7px 1.4fr 1.6fr 1.3fr 1.1fr; align-items: center;
      border: 1px solid var(--line); background: var(--panel); margin: .3rem 0; font-family: 'Share Tech Mono', monospace;
      animation: slidein .4s ease-out; }
    .mstrip .bar { align-self: stretch; background: var(--c); box-shadow: 0 0 10px var(--c); }
    .mstrip .cell { padding: .5rem .8rem; border-left: 1px dashed var(--line); }
    .mstrip .m { font-size: .8rem; letter-spacing: .12em; color: #7fcfa4; }
    .mstrip .a { font-size: 1.35rem; color: var(--g); text-shadow: 0 0 10px rgba(57,255,136,.5); }
    .mstrip .a span, .mstrip .s span { display: block; font-size: .68rem; letter-spacing: .14em; color: #7fcfa4; text-shadow: none; }
    .mstrip .c { font-size: 1.1rem; color: #eafff3; }
    .mstrip .s { font-size: .95rem; letter-spacing: .1em; }
    .board-head { display: grid; grid-template-columns: 7px 1.4fr 1.6fr 1.3fr 1.1fr; font-family: 'Share Tech Mono', monospace;
      font-size: .66rem; letter-spacing: .18em; color: #5fd99a; opacity: .75; margin-top: .6rem; }
    .board-head span { padding: 0 .8rem; }
    @keyframes blink { to { visibility: hidden; } }
    @keyframes slidein { from { opacity: 0; transform: translateX(-12px); } to { opacity: 1; transform: none; } }
    @keyframes fill { from { width: 0 !important; } }
    @media (max-width: 760px) {
      .strip { grid-template-columns: 7px 1fr 1fr; }
    }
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
    """Tampilkan grafik Altair dengan tema radar ATC."""
    mono, head = "IBM Plex Mono, ui-monospace, monospace", "Share Tech Mono, ui-monospace, monospace"
    styled = (chart.configure(background="transparent", font=mono)
              .configure_axis(labelColor="#9fe6bf", titleColor="#5fd99a", gridColor="rgba(57,255,136,0.10)",
                              domainColor="rgba(57,255,136,0.35)", tickColor="rgba(57,255,136,0.35)",
                              labelFont=mono, titleFont=head)
              .configure_legend(labelColor="#c9f7dd", titleColor="#5fd99a", labelFont=mono, titleFont=head)
              .configure_title(color=RADAR, font=head, fontSize=14, anchor="start")
              .configure_view(stroke=None)
              .configure_range(category=MODEL_COLORS))
    st.altair_chart(styled, theme=None, **kw)


def flight_strip(label, conf, prob, class_names, source, elapsed=None):
    """Hasil prediksi dalam bentuk 'flight progress strip' ala menara kontrol."""
    cat, _ = category_probs(prob, class_names)
    kat, peran = CATEGORY.get(label, ("Lainnya", "-"))
    if conf >= 0.8:
        status, scls = "■ LOCKED", "st-lock"
    elif conf >= 0.5:
        status, scls = "◆ TRACKING", "st-track"
    else:
        status, scls = "▲ UNCERTAIN", "st-warn"
    extra = f" · {elapsed:.0f} MS" if elapsed is not None else ""
    st.markdown(
        f'<div class="strip-head"><span>FLIGHT STRIP // {source.upper()}</span><span>{status}</span></div>'
        f'<div class="strip" style="--c:{CAT_COLOR.get(kat, RADAR)}">'
        f'<div class="bar"></div>'
        f'<div class="cell"><div class="k">Aircraft</div><div class="big">{label.upper()}</div></div>'
        f'<div class="cell"><div class="k">Kategori · Peran</div><div class="v">{kat.upper()} · {peran.upper()}</div>'
        f'<div class="sub">P({kat}) = {cat.get(kat, 0):.1%}</div></div>'
        f'<div class="cell"><div class="k">Confidence</div><div class="v">{conf:.1%}</div>'
        f'<div class="meter"><i style="width:{conf * 100:.1f}%"></i></div></div>'
        f'<div class="cell"><div class="k">Status</div><div class="v {scls}">{status.split(" ")[1]}</div>'
        f'<div class="sub">{len(class_names)} KELAS{extra}</div></div>'
        f'</div>', unsafe_allow_html=True)


def mini_strip(model_name, label, conf, correct=None, note=""):
    """Baris ringkas di 'papan radar': satu baris per model."""
    kat, peran = CATEGORY.get(label, ("Lainnya", "-"))
    if correct is None:
        st_txt, scls = ("LOCKED", "st-lock") if conf >= 0.8 else (("TRACKING", "st-track") if conf >= 0.5
                                                               else ("UNCERTAIN", "st-warn"))
    else:
        st_txt, scls = ("✔ BENAR", "st-lock") if correct else ("✖ SALAH", "st-warn")
    return (f'<div class="mstrip" style="--c:{CAT_COLOR.get(kat, RADAR)}"><div class="bar"></div>'
            f'<div class="cell m">{model_name.upper()}</div>'
            f'<div class="cell a">{label.upper()}<span>{kat.upper()} · {peran.upper()}</span></div>'
            f'<div class="cell c">{conf:.1%}<div class="meter"><i style="width:{conf * 100:.1f}%"></i></div></div>'
            f'<div class="cell s {scls}">{st_txt}<span>{note}</span></div></div>')


def radar_hero(mode, test_acc):
    """Header: layar radar berputar + panel status dengan jam UTC."""
    components.html(f"""
<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
  html,body{{margin:0;background:transparent;color:#c9f7dd;font-family:'Share Tech Mono',monospace;overflow:hidden}}
  .wrap{{display:flex;gap:28px;align-items:center;flex-wrap:wrap;padding:6px 4px}}
  .radar{{position:relative;width:178px;height:178px;border-radius:50%;flex:none;
    background:
      radial-gradient(circle, transparent 0 28%, rgba(57,255,136,.35) 28.5% 29%, transparent 29.5% 52%,
                      rgba(57,255,136,.35) 52.5% 53%, transparent 53.5% 76%, rgba(57,255,136,.35) 76.5% 77%, transparent 77.5%),
      radial-gradient(circle, #072a1b 0%, #031009 70%);
    border:1px solid rgba(57,255,136,.6);box-shadow:0 0 30px rgba(57,255,136,.25), inset 0 0 30px rgba(57,255,136,.15)}}
  .radar:before,.radar:after{{content:"";position:absolute;background:rgba(57,255,136,.35)}}
  .radar:before{{left:50%;top:0;bottom:0;width:1px}} .radar:after{{top:50%;left:0;right:0;height:1px}}
  .sweep{{position:absolute;inset:0;border-radius:50%;
    background:conic-gradient(from 0deg, rgba(57,255,136,.55), rgba(57,255,136,.12) 40deg, transparent 70deg);
    animation:spin 3.2s linear infinite}}
  .blip{{position:absolute;width:7px;height:7px;border-radius:50%;background:#39ff88;box-shadow:0 0 10px #39ff88;
    animation:ping 3.2s ease-out infinite}}
  .blip.a{{top:30%;left:62%;animation-delay:.25s}}
  .blip.b{{top:64%;left:30%;animation-delay:1.9s;background:#ffb000;box-shadow:0 0 10px #ffb000}}
  .blip.c{{top:70%;left:68%;animation-delay:1.1s}}
  @keyframes spin{{to{{transform:rotate(360deg)}}}}
  @keyframes ping{{0%{{opacity:1;transform:scale(1.3)}}60%{{opacity:.25;transform:scale(1)}}100%{{opacity:1}}}}
  .title{{font-size:46px;letter-spacing:.14em;color:#39ff88;text-shadow:0 0 18px rgba(57,255,136,.7);line-height:1}}
  .sub{{font-size:13px;letter-spacing:.32em;color:#7fcfa4;margin:6px 0 14px}}
  .grid{{display:grid;grid-template-columns:auto auto;gap:4px 18px;font-size:14px}}
  .k{{color:#5fd99a;opacity:.8}} .v{{color:#eafff3}} .on{{color:#39ff88}}
  .dot{{display:inline-block;width:8px;height:8px;border-radius:50%;background:#39ff88;box-shadow:0 0 8px #39ff88;
    margin-right:6px;animation:bl 1.2s steps(2,start) infinite}}
  @keyframes bl{{to{{visibility:hidden}}}}
  .tagline{{margin-top:12px;font-size:12px;color:#9fe6bf;opacity:.85;max-width:560px;font-family:monospace}}
</style></head><body>
<div class="wrap">
  <div class="radar"><div class="sweep"></div><div class="blip a"></div><div class="blip b"></div><div class="blip c"></div></div>
  <div>
    <div class="title">SKYID</div>
    <div class="sub">AIR TRAFFIC RECOGNITION SYSTEM</div>
    <div class="grid">
      <span class="k">STATUS</span><span class="v on"><span class="dot"></span>ONLINE</span>
      <span class="k">MODE</span><span class="v">{mode.upper()}</span>
      <span class="k">MODELS</span><span class="v">CNN · EFFNETV2-B0 · CONVNEXT-T</span>
      <span class="k">TARGETS</span><span class="v">8 KELAS · SIPIL / MILITER</span>
      <span class="k">TEST ACC</span><span class="v on">{test_acc}</span>
      <span class="k">UTC</span><span class="v" id="clk">--:--:--</span>
    </div>
    <div class="tagline">Identifikasi otomatis jenis pesawat sipil &amp; militer dari foto, untuk mendukung pemantauan lalu lintas udara.</div>
  </div>
</div>
<script>
  const c=document.getElementById('clk');
  function t(){{const d=new Date();c.textContent=d.toISOString().substring(11,19)+'Z';}}
  t(); setInterval(t,1000);
</script></body></html>""", height=215)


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
    g = (57, 255, 136)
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
    d.rectangle([tx, ty, tx + tw + 8, ty + th + 8], fill=(4, 20, 12), outline=g, width=1)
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
# Sidebar
# =====================================================================
meta = load_json("metadata.json")
metrics = load_json("metrics.json")

with st.sidebar:
    st.header("◉ Control Panel")
    choice = st.radio("Model", list(MODEL_LABELS.values()) + [ENSEMBLE], index=3,
                      help="Ensemble = rata-rata probabilitas EfficientNetV2-B0 dan ConvNeXt-Tiny. "
                           "CNN from scratch adalah model baseline.")
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True,
                         help="Heatmap bagian gambar yang paling memengaruhi prediksi.")
    lock_on = st.toggle("Target lock", value=True,
                        help="Kotak penanda di area yang paling diperhatikan model (dihitung dari Grad-CAM).")
    top_k = st.slider("Jumlah kelas teratas", 3, 8, 3)
    st.divider()
    st.caption("Dataset: Aircraft Image Dataset (Mendeley Data, CC BY 4.0) · Final Exam ML 2026")

_best = max(metrics, key=lambda r: r["accuracy"]) if metrics else None
radar_hero(choice, f'{_best["accuracy"]:.2%} ({_best["model"].split(" (")[0]})' if _best else "-")

if meta is None:
    st.error("File `models/metadata.json` tidak ditemukan. Salin isi folder `models/` hasil training ke repo ini.")
    st.stop()

CLASS_NAMES = meta["class_names"]
IMG_SIZE = meta["img_size"]

tab_pred, tab_log, tab_vs, tab_rob, tab_cmp, tab_data = st.tabs(
    ["🔍 Prediksi", "📋 Log Pemantauan", "⚔️ Bandingkan Model", "🌫️ Uji Ketahanan", "📊 Evaluasi Model",
     "🗂️ Dataset"])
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
            st.subheader("🔥 Grad-CAM: bagian yang diperhatikan model")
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
                st.success(f"■ ALL MODELS AGREE — semua model sepakat: **{next(iter(top_preds.values()))}**")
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

        st.subheader("📡 Radar board")
        st.markdown('<div class="board-head"><span></span><span>MODEL</span><span>AIRCRAFT</span>'
                    '<span>CONFIDENCE</span><span>STATUS</span></div>', unsafe_allow_html=True)
        st.markdown("".join(
            mini_strip(name, CLASS_NAMES[int(p.argmax())], float(p.max()),
                       note=f"#2 {CLASS_NAMES[int(np.argsort(p)[-2])]} {np.sort(p)[-2]:.0%}")
            for name, p in p_all_named.items()), unsafe_allow_html=True)

        if show_cam:
            st.subheader("🔥 Grad-CAM tiap model")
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

        st.subheader("🎛️ Simulasi manual")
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

        st.subheader("📉 Kurva ketahanan")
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
        atc_chart((base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#051510", RADAR])))
                         + base.mark_text(font="Share Tech Mono, monospace", fontSize=13).encode(
                             text="Jumlah:Q",
                             color=alt.condition(alt.datum.Jumlah > 40, alt.value("#02110a"), alt.value("#c9f7dd")))).properties(height=380),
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
