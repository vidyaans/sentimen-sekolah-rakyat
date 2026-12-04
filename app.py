"""
app.py - Aplikasi Streamlit: Klasifikasi Sentimen Komentar "Program Sekolah Rakyat"
Menjalankan lokal      : streamlit run app.py
Deploy                 : Streamlit Community Cloud (https://streamlit.io/cloud)

Fungsi (muat model, prediksi, kata berpengaruh) sama dengan versi sebelumnya.
Yang berubah hanya tampilan: tema, kartu hasil, grafik, dan tata letak.
"""
import html
import json
import os
from collections import Counter

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import preprocess_klasik, preprocess_transformer

# ---------------------------------------------------------------------------
# Pengaturan halaman
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Sentimen Sekolah Rakyat", page_icon="🏫", layout="wide")

FOLDER = os.path.dirname(os.path.abspath(__file__))
LABEL_URUT = ["Negatif", "Netral", "Positif"]      # urutan kolom probabilitas model

# Warna tiap label: dipakai sama persis di semua grafik, kartu, dan tabel
WARNA = {"Negatif": "#C23B31", "Netral": "#B58500", "Positif": "#2F7D4F"}        # garis dan isi grafik
WARNA_TEKS = {"Negatif": "#A82C23", "Netral": "#7D5C00", "Positif": "#1F6A3F"}   # teks (kontras lebih kuat)
LATAR = {"Negatif": "#F9E5E3", "Netral": "#FBF1D3", "Positif": "#E4F2EA"}        # latar lembut
BIRU = "#17365D"

MAKNA = {
    "Positif": "Komentar ini bernada mendukung program.",
    "Negatif": "Komentar ini bernada menolak atau mengkritik program.",
    "Netral": "Komentar ini bersifat informatif, tanpa dukungan atau penolakan.",
}
DEFINISI_LABEL = {
    "Positif": "Mendukung kebijakan",
    "Negatif": "Menolak atau mengkritik",
    "Netral": "Informatif, tanpa dukungan atau penolakan",
}

MODEL_KLASIK = {
    "Naive Bayes": "models/naive_bayes.joblib",
    "Logistic Regression": "models/logistic_regression.joblib",
}
INFO_MODEL = {
    "Naive Bayes": "Cepat dan sederhana. Menghitung peluang tiap label dari frekuensi kata.",
    "Logistic Regression": "Memberi bobot pada tiap kata, sehingga kata penentu prediksi bisa ditampilkan.",
    "IndoBERT": "Model Transformer yang membaca konteks seluruh kalimat. Lebih berat dijalankan.",
}

CONTOH_KOMENTAR = {
    "Contoh positif": "Program ini bagus banget, semoga anak-anak dari keluarga kurang mampu bisa sekolah dan sukses 🙏",
    "Contoh negatif": "Daripada bangun sekolah baru, mending perbaiki sekolah yang sudah ada. Banyak gedung hampir roboh!",
    "Contoh netral": "Sekolah Rakyat ini menerima siswa dari keluarga miskin dan miskin ekstrem sesuai data DTSEN.",
    "Contoh campuran": "Saya mendukung programnya, tapi pelaksanaannya harus dibenahi dulu.",
}

# ---------------------------------------------------------------------------
# Tampilan (CSS)
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Figtree:wght@400;500;600;700&display=swap');

:root {
  --kertas: #F6F7F9;
  --tinta: #1C2433;
  --tinta-redup: #566074;
  --biru: #17365D;
  --garis: #D9DEE7;
  --positif: #2F7D4F;
  --negatif: #C23B31;
  --netral: #B58500;
}

.stApp { background: var(--kertas); font-family: 'Figtree', system-ui, -apple-system, 'Segoe UI', sans-serif; color: var(--tinta); }
.stApp .block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 3rem; }
footer { visibility: hidden; }

/* ---------- Judul halaman ---------- */
.stApp .hero { margin: 0 0 1.6rem 0; }
.stApp .hero h1.judul-utama {
  font-family: 'Bricolage Grotesque', 'Figtree', sans-serif;
  font-weight: 800; font-size: 2.7rem; line-height: 1.08; letter-spacing: -0.02em;
  color: var(--biru); margin: 0 0 .6rem 0; padding: 0;
}
.stApp .hero p.pengantar { max-width: 62ch; margin: 0; font-size: 1.08rem; line-height: 1.6; color: var(--tinta-redup); }
.stApp .hero .pita { display: flex; width: 132px; height: 6px; margin-top: 1.1rem; border-radius: 3px; overflow: hidden; }
.stApp .hero .pita span { flex: 1; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #EAEFF6; border-right: 1px solid var(--garis); }
.sb-judul { font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; font-weight: 700; font-size: 1.3rem; color: var(--biru); margin: .2rem 0 .8rem 0; }
.sb-subjudul { font-weight: 700; color: var(--biru); margin: 1.4rem 0 .2rem 0; }
.sb-kartu { background: #fff; border: 1px solid var(--garis); border-left: 4px solid var(--biru); border-radius: 4px; padding: .75rem .9rem; font-size: .92rem; line-height: 1.5; color: var(--tinta); }
.sb-kartu .sb-skor { margin-top: .5rem; font-weight: 700; color: var(--biru); }
.legenda { display: flex; gap: .7rem; align-items: flex-start; margin: .75rem 0; font-size: .93rem; line-height: 1.45; color: var(--tinta); }
.legenda i { flex: 0 0 12px; height: 12px; border-radius: 50%; margin-top: .3rem; }
.legenda b { display: block; }

/* ---------- Tab ---------- */
button[data-baseweb="tab"] { padding: .65rem 1.1rem; }
button[data-baseweb="tab"] p { font-size: 1rem; font-weight: 600; }

/* ---------- Tombol ---------- */
[data-testid="stBaseButton-primary"], button[kind="primary"] {
  background: var(--biru); border: 1px solid var(--biru); color: #fff;
  font-weight: 700; padding: .55rem 1.6rem; border-radius: 6px;
}
[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover { background: #0F2645; border-color: #0F2645; color: #fff; }
[data-testid="stBaseButton-secondary"], button[kind="secondary"] { border: 1px solid var(--garis); border-radius: 8px; background: #fff; color: var(--tinta); font-weight: 600; }
[data-testid="stBaseButton-secondary"]:hover, button[kind="secondary"]:hover { border-color: var(--biru); color: var(--biru); }
button:focus-visible { outline: 3px solid #7FA6D6; outline-offset: 2px; }

/* ---------- Kolom isian ---------- */
.stApp textarea { font-size: 1rem; line-height: 1.55; }

/* ---------- Kartu angka ---------- */
.tile { background: #fff; border: 1px solid var(--garis); border-left: 5px solid var(--w); border-radius: 4px; padding: .85rem 1.05rem; }
.tile .tile-angka { font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; font-size: 2rem; font-weight: 800; line-height: 1.1; color: var(--tinta); }
.tile .tile-judul { margin-top: .25rem; font-size: .93rem; color: var(--tinta-redup); }

/* ---------- Hasil prediksi: stempel ---------- */
.vonis { display: flex; align-items: center; gap: 2rem; padding: 1.5rem 1.7rem; background: var(--latar); border: 1px solid var(--garis); border-radius: 6px; margin: .4rem 0 1rem 0; }
.vonis .stempel {
  flex: 0 0 auto; margin-left: .4rem;
  font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; font-weight: 800; font-size: 2.4rem; line-height: 1;
  padding: .55rem 1.2rem; color: var(--teks); border: 4px solid var(--warna); border-radius: 8px;
  outline: 2px solid var(--warna); outline-offset: 4px; background: rgba(255,255,255,.55);
  transform: rotate(-4deg); animation: cap .28s ease-out;
}
@keyframes cap { from { transform: rotate(-11deg) scale(1.5); opacity: 0; } to { transform: rotate(-4deg) scale(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .vonis .stempel { animation: none; } }
.vonis .vonis-judul { font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; font-size: 1.35rem; font-weight: 700; color: var(--tinta); line-height: 1.3; }
.vonis .vonis-sub { margin-top: .35rem; color: var(--tinta-redup); font-size: .98rem; }

/* ---------- Batang probabilitas ---------- */
.prob-judul { font-weight: 700; margin: .2rem 0 .3rem 0; color: var(--tinta); }
.prob-baris { display: grid; grid-template-columns: 64px 1fr 52px; align-items: center; gap: .75rem; margin: .6rem 0; font-size: .96rem; }
.prob-trek { height: 12px; background: #E1E6EE; border-radius: 6px; overflow: hidden; }
.prob-isi { height: 100%; border-radius: 6px; }
.prob-angka { text-align: right; font-weight: 700; }

/* ---------- Kata berpengaruh ---------- */
.chip { display: inline-block; margin: .22rem .4rem .22rem 0; padding: .28rem .7rem; border-radius: 999px; background: var(--latar); border: 1px solid var(--warna); color: var(--teks); font-size: .92rem; }
.chip small { margin-left: .4rem; opacity: .75; }

/* ---------- Sorotan model terbaik ---------- */
.unggul { background: #fff; border: 1px solid var(--garis); border-left: 5px solid var(--biru); border-radius: 4px; padding: 1rem 1.2rem; margin: .3rem 0 1.1rem 0; line-height: 1.55; }
.unggul .unggul-judul { font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; font-size: 1.25rem; font-weight: 700; color: var(--biru); }

@media (max-width: 640px) {
  .stApp .hero h1.judul-utama { font-size: 2rem; }
  .vonis { flex-direction: column; align-items: flex-start; gap: 1.3rem; }
  .vonis .stempel { font-size: 2rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def rapat(teks_html):
    """Merapatkan HTML jadi satu baris agar tidak dibaca sebagai blok kode oleh Markdown."""
    return "".join(baris.strip() for baris in teks_html.strip().splitlines())


def tampil_tabel(data, **kw):
    """st.dataframe selebar kolom; tahan terhadap perbedaan versi Streamlit."""
    try:
        st.dataframe(data, width="stretch", **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kw)


def tampil_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def warnai_label(data, kolom):
    """Memberi warna latar lembut pada kolom label sesuai warna labelnya."""
    def sel(v):
        if v in WARNA:
            return f"background-color:{LATAR[v]};color:{WARNA_TEKS[v]};font-weight:600"
        return ""
    styler = data.style
    terapkan = styler.map if hasattr(styler, "map") else styler.applymap
    return terapkan(sel, subset=[kolom])


def kartu_angka(angka, judul, warna):
    return rapat(f'<div class="tile" style="--w:{warna}"><div class="tile-angka">{angka}</div>'
                 f'<div class="tile-judul">{html.escape(str(judul))}</div></div>')


def kartu_vonis(hasil, yakin, nama_model):
    gaya = f"--warna:{WARNA[hasil]};--teks:{WARNA_TEKS[hasil]};--latar:{LATAR[hasil]}"
    return rapat(f"""
    <div class="vonis" style="{gaya}">
      <div class="stempel">{hasil}</div>
      <div>
        <div class="vonis-judul">{MAKNA[hasil]}</div>
        <div class="vonis-sub">Keyakinan model {yakin * 100:.0f}% (model {html.escape(nama_model)})</div>
      </div>
    </div>""")


def batang_probabilitas(p):
    baris = ""
    for label, nilai in zip(LABEL_URUT, p):
        baris += (f'<div class="prob-baris"><span>{label}</span>'
                  f'<div class="prob-trek"><div class="prob-isi" style="width:{nilai * 100:.1f}%;background:{WARNA[label]}"></div></div>'
                  f'<span class="prob-angka">{nilai * 100:.0f}%</span></div>')
    return rapat(f'<div class="prob-judul">Peluang tiap label</div>{baris}')


def chip_kata(kb, label):
    gaya = f"--warna:{WARNA[label]};--teks:{WARNA_TEKS[label]};--latar:{LATAR[label]}"
    isi = "".join(f'<span class="chip" style="{gaya}">{html.escape(str(k))}<small>{v:.2f}</small></span>'
                  for k, v in zip(kb["kata"], kb["kontribusi"]))
    return rapat(f"<div>{isi}</div>")


def chart_label(hitungan):
    data = hitungan.rename_axis("label").reset_index(name="jumlah")
    return (alt.Chart(data)
            .mark_bar(cornerRadiusEnd=3, size=44)
            .encode(x=alt.X("label:N", sort=LABEL_URUT, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                    y=alt.Y("jumlah:Q", title="Jumlah komentar"),
                    color=alt.Color("label:N", legend=None,
                                    scale=alt.Scale(domain=LABEL_URUT, range=[WARNA[l] for l in LABEL_URUT])),
                    tooltip=[alt.Tooltip("label:N", title="Label"), alt.Tooltip("jumlah:Q", title="Jumlah")])
            .properties(height=260))


def chart_kata(top, warna):
    return (alt.Chart(top)
            .mark_bar(color=warna, cornerRadiusEnd=3)
            .encode(y=alt.Y("kata:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13)),
                    x=alt.X("frekuensi:Q", title="Frekuensi"),
                    tooltip=[alt.Tooltip("kata:N", title="Kata"), alt.Tooltip("frekuensi:Q", title="Frekuensi")])
            .properties(height=480))


# ---------------------------------------------------------------------------
# Fungsi pemuat (di-cache agar model hanya dimuat sekali)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model_klasik(nama):
    return joblib.load(os.path.join(FOLDER, MODEL_KLASIK[nama]))


@st.cache_data
def muat_config_transformer():
    path = os.path.join(FOLDER, "config_transformer.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource(show_spinner="Memuat model Transformer dari Hugging Face (pertama kali agak lama)...")
def muat_transformer(repo_id):
    import torch  # diimpor di sini agar aplikasi tetap ringan jika Transformer tidak dipakai
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id)
    model.eval()
    return tokenizer, model


@st.cache_data
def muat_dataset():
    path = os.path.join(FOLDER, "dataset_berlabel.csv")
    if not os.path.exists(path):
        return None
    ds = pd.read_csv(path)
    return ds[ds["label"].isin(LABEL_URUT)].reset_index(drop=True)   # label di luar tiga kelas diabaikan


@st.cache_data
def muat_hasil_evaluasi():
    path = os.path.join(FOLDER, "data", "hasil_evaluasi.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(show_spinner="Menghitung kata teratas...")
def frekuensi_kata(pilih, top=20):
    ds = muat_dataset()
    subset = ds if pilih == "Semua" else ds[ds["label"] == pilih]
    hitung = Counter(t for teks_ in subset["teks"].astype(str)
                     for t in preprocess_klasik(teks_, kembalikan_token=True))
    return pd.DataFrame(hitung.most_common(top), columns=["kata", "frekuensi"])


# ---------------------------------------------------------------------------
# Fungsi prediksi
# ---------------------------------------------------------------------------
def prediksi_klasik(nama, daftar_teks):
    """Mengembalikan (label, probabilitas[n,3], teks_bersih). Urutan kolom = LABEL_URUT."""
    pipe = muat_model_klasik(nama)
    bersih = [preprocess_klasik(t) for t in daftar_teks]
    kelas = list(pipe.classes_)
    proba = pipe.predict_proba(bersih)
    proba = pd.DataFrame(proba, columns=kelas)[LABEL_URUT].values
    label = [LABEL_URUT[i] for i in proba.argmax(axis=1)]
    return label, proba, bersih


def prediksi_transformer(repo_id, daftar_teks):
    import torch

    tokenizer, model = muat_transformer(repo_id)
    teks = [preprocess_transformer(t) for t in daftar_teks]
    semua = []
    for i in range(0, len(teks), 16):
        enc = tokenizer(teks[i:i + 16], truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad():
            semua.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    proba = np.vstack(semua)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    proba = pd.DataFrame(proba, columns=[id2label[i] for i in range(proba.shape[1])])[LABEL_URUT].values
    label = [LABEL_URUT[i] for i in proba.argmax(axis=1)]
    return label, proba, teks


def prediksi(nama_model, daftar_teks, config_tf):
    if nama_model in MODEL_KLASIK:
        return prediksi_klasik(nama_model, daftar_teks)
    return prediksi_transformer(config_tf[nama_model], daftar_teks)


def kata_berpengaruh(nama, teks_bersih, label, top=8):
    """Kata dengan kontribusi terbesar pada kelas prediksi (hanya Logistic Regression)."""
    pipe = muat_model_klasik(nama)
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    tfidf = pipe.named_steps["tfidf"]
    x = tfidf.transform([teks_bersih])
    baris = list(clf.classes_).index(label)
    kontribusi = x.multiply(clf.coef_[baris]).toarray().ravel()
    kosa = np.array(tfidf.get_feature_names_out())
    ada = np.where(x.toarray().ravel() > 0)[0]
    if len(ada) == 0:
        return None
    urut = ada[np.argsort(-kontribusi[ada])][:top]
    return pd.DataFrame({"kata": kosa[urut], "kontribusi": kontribusi[urut].round(3)})


def isi_contoh(teks):
    st.session_state["komentar"] = teks


def acak_ulang():
    st.session_state["benih_contoh"] = st.session_state.get("benih_contoh", 1) + 1


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
config_tf = muat_config_transformer()
hasil_eval = muat_hasil_evaluasi()
pilihan_model = list(MODEL_KLASIK.keys()) + list(config_tf.keys())

with st.sidebar:
    st.markdown('<div class="sb-judul">Pengaturan</div>', unsafe_allow_html=True)
    nama_model = st.selectbox("Model yang dipakai", pilihan_model, index=min(1, len(pilihan_model) - 1))

    skor = ""
    if hasil_eval is not None and "F1-score" in hasil_eval.columns and nama_model in set(hasil_eval["Model"]):
        f1 = hasil_eval.loc[hasil_eval["Model"] == nama_model, "F1-score"].iloc[0]
        skor = f'<div class="sb-skor">F1-score pada data uji: {f1:.3f}</div>'
    st.markdown(rapat(f'<div class="sb-kartu">{INFO_MODEL.get(nama_model, "")}{skor}</div>'), unsafe_allow_html=True)
    if not config_tf:
        st.caption("IndoBERT belum dihubungkan, jadi hanya model klasik yang tersedia.")

    legenda = "".join(
        f'<div class="legenda"><i style="background:{WARNA[l]}"></i><div><b>{l}</b>{DEFINISI_LABEL[l]}</div></div>'
        for l in ["Positif", "Negatif", "Netral"])
    st.markdown('<div class="sb-subjudul">Arti label</div>', unsafe_allow_html=True)
    st.markdown(rapat(legenda), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Judul halaman
# ---------------------------------------------------------------------------
pita = f'<span style="background:{WARNA["Negatif"]}"></span><span style="background:{WARNA["Netral"]}"></span><span style="background:{WARNA["Positif"]}"></span>'
st.markdown(rapat(f"""
<div class="hero">
  <h1 class="judul-utama">Sentimen Program Sekolah Rakyat</h1>
  <p class="pengantar">Tempel komentar YouTube tentang Sekolah Rakyat, lalu lihat apakah nadanya mendukung,
  mengkritik, atau netral. Model dilatih dari komentar masyarakat yang diberi label secara manual.</p>
  <div class="pita">{pita}</div>
</div>"""), unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Cek satu komentar", "Cek banyak komentar", "Performa model", "Jelajah dataset"])

# ----- Tab 1: satu komentar -----
with tab1:
    st.session_state.setdefault("komentar", "")
    st.caption("Belum punya komentar? Coba salah satu contoh ini.")
    kolom_contoh = st.columns([1, 1, 1, 1, 2])
    for kol, (nama, isi) in zip(kolom_contoh, CONTOH_KOMENTAR.items()):
        kol.button(nama, key=f"btn_{nama}", on_click=isi_contoh, args=(isi,))

    st.text_area("Komentar yang ingin dicek", key="komentar", height=130,
                 placeholder="Contoh: Sekolah Rakyat ini sangat membantu anak dari keluarga tidak mampu")
    cek = st.button("Cek sentimen", type="primary")

    if cek:
        teks = st.session_state["komentar"]
        if not teks.strip():
            st.warning("Tulis komentar dulu, lalu klik Cek sentimen.")
        else:
            try:
                with st.spinner("Membaca komentar..."):
                    label, proba, bersih = prediksi(nama_model, [teks], config_tf)
            except Exception as e:
                st.error(f"Model tidak bisa dijalankan: {e}")
            else:
                hasil, p = label[0], proba[0]
                st.markdown(kartu_vonis(hasil, float(p.max()), nama_model), unsafe_allow_html=True)
                if p.max() < 0.5:
                    st.info("Model kurang yakin. Komentar bernada campuran atau sangat singkat biasanya sulit dibaca model.")

                kiri, kanan = st.columns([1, 1], gap="large")
                with kiri:
                    st.markdown(batang_probabilitas(p), unsafe_allow_html=True)
                with kanan:
                    if nama_model in MODEL_KLASIK:
                        kb = kata_berpengaruh(nama_model, bersih[0], hasil)
                        if kb is not None:
                            st.markdown(f'<div class="prob-judul">Kata yang paling mendorong prediksi {hasil}</div>',
                                        unsafe_allow_html=True)
                            st.markdown(chip_kata(kb, hasil), unsafe_allow_html=True)
                            st.caption("Angka kecil di tiap kata menunjukkan besar dorongannya.")
                        elif nama_model == "Naive Bayes":
                            st.caption("Penjelasan kata hanya tersedia untuk Logistic Regression.")
                    else:
                        st.caption("Penjelasan kata hanya tersedia untuk model klasik.")

                with st.expander("Lihat teks setelah preprocessing"):
                    st.code(bersih[0] if bersih[0] else "(kosong setelah preprocessing)", language=None)

# ----- Tab 2: CSV -----
with tab2:
    st.write("Unggah file CSV yang punya kolom **teks**. Setiap baris akan diberi label, dan hasilnya bisa diunduh.")
    contoh_csv = pd.DataFrame({"teks": list(CONTOH_KOMENTAR.values())[:3]})
    st.download_button("Unduh contoh format CSV", contoh_csv.to_csv(index=False).encode("utf-8"),
                       file_name="contoh_format.csv", mime="text/csv")
    berkas = st.file_uploader("File CSV", type=["csv"])
    if berkas is not None:
        try:
            data = pd.read_csv(berkas)
        except Exception as e:
            st.error(f"File tidak bisa dibaca sebagai CSV: {e}")
            data = None
        if data is not None:
            if "teks" not in data.columns:
                st.error("Kolom 'teks' tidak ditemukan. Pastikan baris pertama file berisi nama kolom: teks.")
            else:
                data["teks"] = data["teks"].fillna("").astype(str)
                if len(data) > 500:
                    st.warning("File berisi lebih dari 500 baris, jadi hanya 500 baris pertama yang diproses.")
                    data = data.head(500)
                try:
                    with st.spinner("Memberi label pada semua komentar..."):
                        label, proba, _ = prediksi(nama_model, data["teks"].tolist(), config_tf)
                except Exception as e:
                    st.error(f"Model tidak bisa dijalankan: {e}")
                else:
                    data["prediksi"] = label
                    data["keyakinan"] = proba.max(axis=1).round(3)
                    hitungan = data["prediksi"].value_counts().reindex(LABEL_URUT, fill_value=0)

                    st.markdown(f"**Hasil untuk {len(data)} komentar** (model {nama_model})")
                    kt = st.columns(3)
                    for kol, l in zip(kt, ["Positif", "Negatif", "Netral"]):
                        persen = hitungan[l] / len(data) * 100 if len(data) else 0
                        kol.markdown(kartu_angka(int(hitungan[l]), f"{l} ({persen:.0f}%)", WARNA[l]), unsafe_allow_html=True)

                    st.write("")
                    kiri, kanan = st.columns([2, 3], gap="large")
                    with kiri:
                        tampil_chart(chart_label(hitungan))
                    with kanan:
                        tampil_tabel(warnai_label(data, "prediksi"), hide_index=True,
                                     column_config={"keyakinan": st.column_config.ProgressColumn(
                                         "Keyakinan", min_value=0.0, max_value=1.0, format="%.2f")})
                    st.download_button("Unduh hasil (CSV)", data.to_csv(index=False).encode("utf-8"),
                                       file_name="hasil_prediksi.csv", mime="text/csv", type="primary")

# ----- Tab 3: performa model -----
with tab3:
    if hasil_eval is None:
        st.info("File data/hasil_evaluasi.csv belum tersedia.")
    else:
        kolom_metrik = [k for k in ["Accuracy", "Precision", "Recall", "F1-score"] if k in hasil_eval.columns]
        if "F1-score" in hasil_eval.columns and len(hasil_eval):
            terbaik = hasil_eval.sort_values("F1-score", ascending=False).iloc[0]
            st.markdown(rapat(f"""
            <div class="unggul">
              <div class="unggul-judul">Model terbaik: {html.escape(str(terbaik["Model"]))}</div>
              F1-score {terbaik["F1-score"]:.3f} pada data uji. F1-score dipakai sebagai patokan karena menilai
              ketiga label secara adil, termasuk label Netral yang jumlahnya paling sedikit.
            </div>"""), unsafe_allow_html=True)

        st.markdown("**Perbandingan semua model**")
        st.caption("Nilai 0 sampai 1, makin tinggi makin baik. Precision, Recall, dan F1-score adalah rata-rata dari ketiga label.")
        tampil_tabel(hasil_eval, hide_index=True,
                     column_config={k: st.column_config.ProgressColumn(k, min_value=0.0, max_value=1.0, format="%.3f")
                                    for k in kolom_metrik})
        warna_metrik = ["#17365D", "#3E6FA3", "#8FB1D6", "#C4D5EA"][:len(kolom_metrik)]
        st.bar_chart(hasil_eval.set_index("Model")[kolom_metrik], color=warna_metrik)

    path_cm = os.path.join(FOLDER, "gambar", "cm_semua_model.png")
    if os.path.exists(path_cm):
        st.markdown("**Confusion matrix**")
        st.caption("Baris adalah label yang sebenarnya, kolom adalah tebakan model. Angka di diagonal adalah tebakan yang benar.")
        st.image(path_cm)

# ----- Tab 4: jelajah dataset -----
with tab4:
    ds = muat_dataset()
    if ds is None:
        st.info("File dataset_berlabel.csv belum tersedia.")
    else:
        hitungan_ds = ds["label"].value_counts().reindex(LABEL_URUT, fill_value=0)
        kt = st.columns(4)
        kt[0].markdown(kartu_angka(f"{len(ds):,}".replace(",", "."), "Seluruh komentar", BIRU), unsafe_allow_html=True)
        for kol, l in zip(kt[1:], ["Positif", "Negatif", "Netral"]):
            kol.markdown(kartu_angka(int(hitungan_ds[l]), f"{l} ({hitungan_ds[l] / len(ds) * 100:.0f}%)", WARNA[l]),
                         unsafe_allow_html=True)

        st.write("")
        k1, k2 = st.columns(2, gap="large")
        with k1:
            st.markdown("**Jumlah komentar tiap label**")
            tampil_chart(chart_label(hitungan_ds))
        with k2:
            st.markdown("**20 kata paling sering muncul**")
            pilih = st.selectbox("Tampilkan untuk label", ["Semua"] + LABEL_URUT)
            tampil_chart(chart_kata(frekuensi_kata(pilih), WARNA.get(pilih, BIRU)))

        st.markdown("**Contoh komentar**")
        st.button("Acak ulang", on_click=acak_ulang)
        contoh_ds = ds[["teks", "label"]].sample(min(10, len(ds)), random_state=st.session_state.get("benih_contoh", 1))
        tampil_tabel(warnai_label(contoh_ds, "label"), hide_index=True)

st.write("")
st.caption("Proyek Akhir Text Mining. Perbandingan Machine Learning Klasik dan Transformer untuk Klasifikasi Sentimen.")
