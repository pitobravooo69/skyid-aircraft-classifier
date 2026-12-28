"""SkyID — Klasifikasi Pesawat Indonesia (Streamlit web app).

Final Exam Machine Learning 2026.
Model: CNN from scratch, EfficientNetV2-B0, ConvNeXt-Tiny, dan ensemble, dengan Grad-CAM.
"""
import json
import time
from pathlib import Path

import altair as alt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ASSET_DIR = BASE_DIR / "assets"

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
CAT_COLOR = {"Sipil": "#0ea5e9", "Militer": "#16a34a"}

st.set_page_config(page_title="SkyID — Klasifikasi Pesawat", page_icon="✈️", layout="wide")

st.markdown(
    """
    <style>
      .hero {padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
             background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #0ea5e9 100%); color: white;}
      .hero h1 {margin: 0; font-size: 2.1rem;}
      .hero p {margin: .3rem 0 0; opacity: .85;}
      .pred-card {padding: 1rem 1.2rem; border-radius: 14px; border: 1px solid rgba(148,163,184,.35);
                  background: rgba(14,165,233,.08);}
      .pred-card .label {font-size: 1.9rem; font-weight: 700;}
      .pred-card .conf {font-size: 1rem; opacity: .8;}
      .cat-card {padding: .7rem 1rem; border-radius: 12px; margin: .6rem 0; background: rgba(148,163,184,.10);}
      .cat-card .cat {font-size: 1.25rem; font-weight: 700;}
      .cat-card .conf {font-size: .9rem; opacity: .8;}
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


def show_category(prob, class_names):
    cat, role = category_probs(prob, class_names)
    top_cat = max(cat, key=cat.get)
    top_role = max(role, key=role.get)
    st.markdown(
        f'<div class="cat-card" style="border-left:6px solid {CAT_COLOR.get(top_cat, "#64748b")}">'
        f'<div class="conf">Kategori operasional</div>'
        f'<div class="cat">{top_cat} · {top_role.split(" · ")[1]}</div>'
        f'<div class="conf">{" · ".join(f"{k} {v:.1%}" for k, v in sorted(cat.items(), key=lambda t: -t[1]))}</div>'
        f'</div>', unsafe_allow_html=True)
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


# =====================================================================
# Sidebar
# =====================================================================
meta = load_json("metadata.json")
metrics = load_json("metrics.json")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    choice = st.radio("Model", list(MODEL_LABELS.values()) + [ENSEMBLE], index=3,
                      help="Ensemble = rata-rata probabilitas EfficientNetV2-B0 dan ConvNeXt-Tiny. "
                           "CNN from scratch adalah model baseline.")
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True,
                         help="Heatmap bagian gambar yang paling memengaruhi prediksi.")
    top_k = st.slider("Jumlah kelas teratas", 3, 8, 3)
    st.divider()
    st.caption("Dataset: Aircraft Image Dataset (Mendeley Data, CC BY 4.0) · Final Exam ML 2026")

st.markdown(
    '<div class="hero"><h1>✈️ SkyID</h1>'
    "<p>Kenali jenis pesawat dari foto: maskapai sipil sampai pesawat militer Indonesia.</p></div>",
    unsafe_allow_html=True,
)

if meta is None:
    st.error("File `models/metadata.json` tidak ditemukan. Salin isi folder `models/` hasil training ke repo ini.")
    st.stop()

CLASS_NAMES = meta["class_names"]
IMG_SIZE = meta["img_size"]

tab_pred, tab_vs, tab_rob, tab_cmp, tab_data = st.tabs(
    ["🔍 Prediksi", "⚔️ Bandingkan Model", "🌫️ Uji Ketahanan", "📊 Evaluasi Model", "🗂️ Dataset"])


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
    src = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True, label_visibility="collapsed")
    file = (st.file_uploader("Upload foto pesawat", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if src == "Upload file" else st.camera_input("Ambil foto"))

    if file is None:
        st.info("Upload foto pesawat (JPG/PNG) untuk mulai. Tips: pesawat terlihat utuh dan cukup besar di foto.")
    else:
        img = Image.open(file)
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

        col_img, col_res = st.columns([1, 1], gap="large")
        with col_img:
            st.image(img, caption="Gambar input", width="stretch")
        with col_res:
            st.markdown(
                f'<div class="pred-card"><div class="conf">Prediksi ({choice})</div>'
                f'<div class="label">{label}</div>'
                f'<div class="conf">Keyakinan {conf:.1%} · {elapsed:.0f} ms</div></div>',
                unsafe_allow_html=True,
            )
            if conf < 0.5:
                st.warning("Keyakinan rendah. Mungkin foto kurang jelas atau bukan salah satu dari 8 kelas.")
            st.caption(CLASS_INFO.get(label, ""))
            show_category(prob, CLASS_NAMES)

            order = np.argsort(prob)[::-1][:top_k]
            chart_df = pd.DataFrame({"Kelas": [CLASS_NAMES[i] for i in order],
                                     "Probabilitas": [float(prob[i]) for i in order]})
            chart = (alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4)
                     .encode(x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                             y=alt.Y("Kelas:N", sort="-x", title=None),
                             color=alt.condition(alt.datum.Kelas == label, alt.value("#0ea5e9"), alt.value("#94a3b8")),
                             tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")])
                     .properties(height=40 * len(order) + 20))
            st.altair_chart(chart, width="stretch")

            if choice == ENSEMBLE:
                rows = [{"Model": MODEL_LABELS[k], "Prediksi": CLASS_NAMES[int(p.argmax())],
                         "Keyakinan": f"{p.max():.1%}"} for k, p in probs.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if show_cam:
            st.subheader("🔥 Grad-CAM: bagian yang diperhatikan model")
            cam_cols = st.columns(len(models))
            for col, (k, m) in zip(cam_cols, models.items()):
                with col:
                    try:
                        cam = grad_cam(m, x, idx)
                        st.image(overlay(img, cam), caption=f"{MODEL_LABELS[k]} → kelas '{label}'",
                                 width="stretch")
                    except Exception as e:  # Grad-CAM gagal tidak boleh menggagalkan prediksi
                        st.caption(f"Grad-CAM tidak tersedia untuk {MODEL_LABELS[k]}: {e}")
            st.caption("Merah = area paling berpengaruh. Model yang baik fokus ke badan, ekor, atau mesin pesawat, "
                       "bukan ke langit atau landasan.")

# =====================================================================
# Tab: Bandingkan semua model pada satu foto
# =====================================================================
with tab_vs:
    st.markdown("Upload **satu foto**, lalu lihat bagaimana **ketiga model dan ensemble** menebaknya secara berdampingan.")
    vs_file = st.file_uploader("Upload foto pesawat", type=["jpg", "jpeg", "png", "bmp", "webp"], key="vs_upload")
    if vs_file is None:
        st.info("Coba foto yang sulit, misalnya Airbus vs Boeing, untuk melihat model mana yang paling yakin.")
    else:
        vs_img = Image.open(vs_file)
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
                st.success(f"✅ Semua model sepakat: **{next(iter(top_preds.values()))}**")
            else:
                st.warning("⚠️ Model **tidak sepakat**. Foto ini termasuk sulit. Lihat detail tiap model di bawah.")
            cats = {name: max(category_probs(p, CLASS_NAMES)[0].items(), key=lambda t: t[1])[0]
                    for name, p in p_all_named.items()}
            if len(set(cats.values())) == 1:
                st.caption(f"Kategori menurut semua model: **{next(iter(cats.values()))}**")
            cols = st.columns(len(p_all_named))
            for col, (name, p) in zip(cols, p_all_named.items()):
                i = int(p.argmax())
                col.metric(name, CLASS_NAMES[i], f"{p[i]:.1%} yakin", delta_color="off")

            classes_show = sorted({CLASS_NAMES[i] for p in p_all_named.values()
                                   for i in np.argsort(p)[::-1][:3]}, key=CLASS_NAMES.index)
            vs_df = pd.DataFrame([{"Model": name, "Kelas": c, "Probabilitas": float(p[CLASS_NAMES.index(c)])}
                                  for name, p in p_all_named.items() for c in classes_show])
            st.altair_chart(
                alt.Chart(vs_df).mark_bar().encode(
                    x=alt.X("Kelas:N", title=None, sort=classes_show), xOffset="Model:N",
                    y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["Model", "Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")],
                ).properties(height=300, title="Probabilitas kelas teratas per model"),
                width="stretch")

        st.dataframe(pd.DataFrame([{"Model": name, "Prediksi": CLASS_NAMES[int(p.argmax())],
                                    "Keyakinan": f"{p.max():.1%}",
                                    "Kandidat ke-2": CLASS_NAMES[int(np.argsort(p)[-2])],
                                    "Prob. ke-2": f"{np.sort(p)[-2]:.1%}"}
                                   for name, p in p_all_named.items()]),
                     hide_index=True, width="stretch")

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
    rob_file = st.file_uploader("Upload foto pesawat", type=["jpg", "jpeg", "png", "bmp", "webp"], key="rob_upload")
    if rob_file is None:
        st.info("Upload foto yang jernih dulu, lalu geser slider gangguan di bawah.")
    else:
        rob_img = Image.open(rob_file).convert("RGB")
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

        rcols = st.columns(len(pert_named))
        for col, (name, p) in zip(rcols, pert_named.items()):
            i = int(p.argmax())
            ok = "✅" if i == ti else "❌"
            col.metric(f"{ok} {name}", CLASS_NAMES[i],
                       f"{(p[ti] - base_named[name][ti]) * 100:+.1f} poin prob. '{true_cls}'",
                       delta_color="normal")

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
                                 "Prob. kelas benar": float(p[ti]), "Benar": int(p.argmax()) == ti,
                                 "Tebakan": CLASS_NAMES[int(p.argmax())]})
                prog.progress((n + 1) / len(levels), text=f"Tingkat {n}/{len(levels) - 1}")
            prog.empty()
            curve = pd.DataFrame(rows)
            st.session_state["rob_curve"] = (test_name, true_cls, curve)

        if "rob_curve" in st.session_state:
            tname, tcls, curve = st.session_state["rob_curve"]
            base = alt.Chart(curve).encode(
                x=alt.X("Tingkat:O", title=f"Tingkat gangguan — {tname}"),
                y=alt.Y("Prob. kelas benar:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                        title=f"Probabilitas '{tcls}'"),
                color="Model:N",
                tooltip=["Model", "Nilai", "Tebakan", alt.Tooltip("Prob. kelas benar:Q", format=".1%")])
            st.altair_chart(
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
                                "Prob. di tingkat terberat": f"{g['Prob. kelas benar'].iloc[-1]:.1%}"})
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
            "Parameter": r.get("params"), "Ukuran (MB)": r.get("size_mb"),
        } for r in metrics])
        st.dataframe(table.style.format({
            "Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1 (macro)": "{:.4f}",
            "Parameter": lambda v: "-" if pd.isna(v) else f"{int(v):,}",
            "Ukuran (MB)": "{:.1f}",
        }), hide_index=True, width="stretch")

        st.subheader("F1-score per kelas")
        f1_df = pd.DataFrame([{"Model": r["model"], "Kelas": c, "F1": v}
                              for r in metrics for c, v in r["f1_per_class"].items()])
        st.altair_chart(
            alt.Chart(f1_df).mark_bar().encode(
                x=alt.X("Kelas:N", title=None), xOffset="Model:N",
                y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1])), color="Model:N",
                tooltip=["Model", "Kelas", alt.Tooltip("F1:Q", format=".3f")]).properties(height=320),
            width="stretch")

        st.subheader("Confusion matrix")
        pick = st.selectbox("Pilih model", [r["model"] for r in metrics])
        r = next(r for r in metrics if r["model"] == pick)
        cm_df = pd.DataFrame(r["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES)
        cm_long = cm_df.reset_index(names="Aktual").melt(id_vars="Aktual", var_name="Prediksi", value_name="Jumlah")
        base = alt.Chart(cm_long).encode(x=alt.X("Prediksi:N", sort=CLASS_NAMES),
                                         y=alt.Y("Aktual:N", sort=CLASS_NAMES))
        st.altair_chart((base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues")))
                         + base.mark_text().encode(text="Jumlah:Q")).properties(height=380),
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
        st.altair_chart(alt.Chart(counts).mark_bar(color="#0ea5e9").encode(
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
