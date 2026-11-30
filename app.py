# Clickbait Checker - UAS Machine Learning
# run: streamlit run app.py
import html
import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_text, tokenize

# setting
st.set_page_config(page_title="Clickbait Checker", page_icon="📰", layout="wide")

NAMA_SITUS = "Clickbait Checker"
SLOGAN = "Cek dulu judulnya, baru klik beritanya."
ANGGOTA = [
    ("Lulu Lydia Andrean", "535250061"),
    ("Meisa Putri Nadira", "535250066"),
    ("Stesa Aurel Titania", "535250074"),
]

MODEL_DIR = Path(__file__).parent / "model"
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "SVM": "svm.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}
CONTOH_JUDUL = [
    "Viral! Pria Ini Lakukan Hal Tak Terduga Saat Hujan Deras, Netizen Terharu",
    "Bikin Melongo, Ternyata Ini Rahasia Awet Muda Artis Berusia 50 Tahun",
    "Pemerintah Umumkan Kenaikan Upah Minimum Provinsi Sebesar 6,5 Persen",
    "BMKG Prakirakan Hujan Lebat di Jabodetabek pada Senin Sore",
    "gokil bgt sumpeh wkwk",   # buat ngetes input aneh
]
BATAS_RAGU = (0.40, 0.60)   # kalau di range ini, model ragu

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]


def tanggal_hari_ini():
    d = date.today()
    return f"{HARI[d.weekday()]}, {d.day} {BULAN[d.month - 1]} {d.year}"


def persen(x, desimal=1):
    # 0.995 -> 99,5%
    return f"{x * 100:.{desimal}f}%".replace(".", ",")


# css
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600;6..72,700&family=Public+Sans:wght@400;500;600;700&display=swap');

:root {
  --kj-navy: #123C8C;
  --kj-merah: #D7262E;
  --kj-hijau: #1E7B4F;
  --kj-tinta: #16181D;
  --kj-abu: #5B6270;
  --kj-garis: #DADDE3;
  --kj-panel: #F3F4F6;
  --kj-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
  --kj-sans: 'Public Sans', 'Segoe UI', Arial, sans-serif;
}

.stApp { background: #FFFFFF; }
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 100% !important; padding: 1.2rem 2.5rem 2rem !important;
}
@media (max-width: 640px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 2rem !important; }
}
html, body, .stApp, .stMarkdown, .stTextArea, .stSelectbox, button {
  font-family: var(--kj-sans);
}

/* masthead */
.kj-masthead {
  background: var(--kj-navy); color: #fff; border-radius: 6px; margin-bottom: 6px;
  padding: 18px 24px 14px; display: flex; align-items: flex-end;
  justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.kj-logo { font-family: var(--kj-serif); font-weight: 700; font-size: 2.6rem;
  line-height: 1; letter-spacing: -0.02em; margin: 0; color: #fff; }
.kj-logo span { display: inline-block; width: 12px; height: 12px; background: var(--kj-merah);
  border-radius: 50%; margin-left: 4px; vertical-align: 0.6em; }
.kj-slogan { font-size: 0.95rem; opacity: 0.85; margin-top: 6px; }
.kj-tanggal { font-size: 0.9rem; opacity: 0.9; text-align: right; }

/* navigasi (tabs) */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 3px solid var(--kj-tinta); }
.stTabs [data-baseweb="tab"] { font-family: var(--kj-sans); font-weight: 600; font-size: 1rem;
  padding: 10px 14px; color: var(--kj-tinta); }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: var(--kj-merah); }

/* judul bagian */
.kj-rubrik { color: var(--kj-merah); font-weight: 700; font-size: 0.9rem; margin: 18px 0 2px; }
.kj-h2 { font-family: var(--kj-serif); font-weight: 700; font-size: 2rem; line-height: 1.15;
  margin: 0 0 8px; color: var(--kj-tinta); letter-spacing: -0.01em; }
.kj-lead { color: var(--kj-abu); font-size: 1.02rem; line-height: 1.6; max-width: 70ch; margin-bottom: 12px; }
.kj-h3 { font-family: var(--kj-serif); font-weight: 600; font-size: 1.25rem; margin: 6px 0 8px;
  padding-bottom: 6px; border-bottom: 2px solid var(--kj-tinta); }

/* hasil */
.kj-artikel { border-top: 4px solid var(--kj-tinta); padding: 18px 0 6px; margin-top: 10px; }
.kj-tag { display: inline-block; color: #fff; font-weight: 700; font-size: 0.85rem;
  padding: 4px 10px; border-radius: 3px; }
.kj-tag.cb { background: var(--kj-merah); }
.kj-tag.non { background: var(--kj-hijau); }
.kj-artikel-judul { font-family: var(--kj-serif); font-weight: 700; font-size: 2.1rem;
  line-height: 1.2; margin: 12px 0 10px; color: var(--kj-tinta); max-width: 40ch; }
.kj-byline { color: var(--kj-abu); font-size: 0.9rem; margin-bottom: 16px; }
.kj-meter { height: 12px; border-radius: 6px; background: #E3F1E9; overflow: hidden; max-width: 560px; }
.kj-meter span { display: block; height: 100%; background: var(--kj-merah); }
.kj-meter-ket { display: flex; justify-content: space-between; max-width: 560px;
  font-size: 0.88rem; color: var(--kj-abu); margin-top: 6px; }
.kj-meter-ket b { color: var(--kj-tinta); font-size: 1.05rem; }
mark.kj-cb { background: #FBD9DA; color: inherit; padding: 0 3px; border-radius: 2px; }
mark.kj-non { background: #D6EEDF; color: inherit; padding: 0 3px; border-radius: 2px; }
.kj-legenda { font-size: 0.85rem; color: var(--kj-abu); margin-top: 10px; }

/* judul contoh */
.st-key-arsip .stButton button {
  width: 100%; justify-content: flex-start; text-align: left; border: none;
  border-bottom: 1px solid var(--kj-garis); border-radius: 0; background: transparent;
  padding: 10px 2px; min-height: 0;
}
.st-key-arsip .stButton button p { font-family: var(--kj-serif); font-size: 1.05rem;
  font-weight: 600; line-height: 1.3; text-align: left; }
.st-key-arsip .stButton button:hover p { color: var(--kj-merah); }
.kj-catatan { background: var(--kj-panel); border-left: 4px solid var(--kj-navy);
  padding: 12px 14px; font-size: 0.9rem; line-height: 1.55; margin-top: 16px; }

/* perbandingan model */
.kj-juara { border: 1px solid var(--kj-garis); border-top: 4px solid var(--kj-merah);
  padding: 14px 16px; margin-bottom: 14px; }
.kj-juara .angka { font-family: var(--kj-serif); font-weight: 700; font-size: 2.2rem; line-height: 1; }
.kj-cm { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
.kj-cm th, .kj-cm td { border: 1px solid var(--kj-garis); padding: 8px; text-align: center; }
.kj-cm th { background: var(--kj-panel); font-weight: 600; }
.kj-cm td.benar { background: #E3F1E9; font-weight: 700; }
.kj-cm td.salah { background: #FCE8E8; }

/* kata pemicu */
.kj-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 14px; }
.kj-chip { border: 1px solid currentColor; border-radius: 999px; padding: 3px 12px;
  font-family: var(--kj-serif); font-weight: 600; line-height: 1.4; }
.kj-chip.cb { color: var(--kj-merah); }
.kj-chip.non { color: var(--kj-hijau); }

/* footer */
.kj-footer { border-top: 3px solid var(--kj-tinta); margin-top: 40px; padding-top: 12px;
  font-size: 0.85rem; color: var(--kj-abu); display: flex; justify-content: space-between;
  gap: 12px; flex-wrap: wrap; }
.kj-footer b { color: var(--kj-tinta); font-family: var(--kj-serif); font-size: 1.05rem; }

@media (max-width: 640px) {
  .kj-logo { font-size: 2rem; }
  .kj-artikel-judul { font-size: 1.6rem; }
  .kj-tanggal { text-align: left; }
}
/* override font bawaan streamlit */
.stMarkdown .kj-masthead p.kj-logo { font-family: var(--kj-serif) !important; font-size: 2.6rem !important;
  font-weight: 700 !important; line-height: 1 !important; margin: 0 !important; color: #fff !important; }
.stMarkdown h2.kj-h2 { font-family: var(--kj-serif) !important; font-size: 2rem !important;
  font-weight: 700 !important; line-height: 1.15 !important; padding: 0 !important; }
.stMarkdown h2.kj-artikel-judul { font-family: var(--kj-serif) !important; font-size: 2.1rem !important;
  font-weight: 700 !important; line-height: 1.2 !important; padding: 0 !important; }
.stMarkdown h2.kj-h2 a, .stMarkdown h2.kj-artikel-judul a,
[data-testid="stHeaderActionElements"] { display: none !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom: 3px solid var(--kj-tinta) !important; }
.stTabs [data-baseweb="tab"] p { font-weight: 600 !important; font-size: 1rem !important; }
@media (max-width: 640px) {
  .stMarkdown .kj-masthead p.kj-logo { font-size: 2rem !important; }
  .stMarkdown h2.kj-artikel-judul { font-size: 1.6rem !important; }
}
</style>
"""


# load model + json
@st.cache_resource
def load_models():
    models = {}
    for nama, file in MODEL_FILES.items():
        path = MODEL_DIR / file
        if path.exists():
            models[nama] = joblib.load(path)
    return models


@st.cache_data
def load_json(nama_file):
    path = MODEL_DIR / nama_file
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def prediksi(model, daftar_judul):
    bersih = [clean_text(j) for j in daftar_judul]
    return model.predict_proba(bersih)[:, 1]


def kosakata_kata(model):
    # ambil vocab dari tfidf kata
    for nama, transformer in model.named_steps["features"].transformer_list:
        if nama == "word":
            return transformer.vocabulary_
    return {}


def highlight_judul(judul, bobot):
    # merah = clickbait, hijau = berita biasa
    potongan = []
    for kata in judul.split():
        skor = sum(bobot.get(t, 0.0) for t in tokenize(clean_text(kata)))
        aman = html.escape(kata)
        if skor > 0.8:
            potongan.append(f"<mark class='kj-cb'>{aman}</mark>")
        elif skor < -0.8:
            potongan.append(f"<mark class='kj-non'>{aman}</mark>")
        else:
            potongan.append(aman)
    return " ".join(potongan)


# html
def html_masthead():
    return f"""
<div class="kj-masthead">
  <div>
    <p class="kj-logo">{NAMA_SITUS}<span></span></p>
    <div class="kj-slogan">{SLOGAN}</div>
  </div>
  <div class="kj-tanggal">{tanggal_hari_ini()}<br>Detektor judul berita clickbait</div>
</div>"""


def html_artikel(judul, p, nama_model, bobot):
    cb = p >= 0.5
    tag = "<span class='kj-tag cb'>Clickbait</span>" if cb else "<span class='kj-tag non'>Bukan clickbait</span>"
    isi_judul = highlight_judul(judul, bobot) if bobot else html.escape(judul)
    return f"""
<article class="kj-artikel">
  {tag}
  <h2 class="kj-artikel-judul">{isi_judul}</h2>
  <div class="kj-byline">Dianalisis dengan {nama_model}, {tanggal_hari_ini()}</div>
  <div class="kj-meter" role="img" aria-label="Peluang clickbait {persen(p)}"><span style="width:{p * 100:.1f}%"></span></div>
  <div class="kj-meter-ket"><span><b>{persen(p)}</b> peluang clickbait</span><span>{persen(1 - p)} berita biasa</span></div>
</article>"""


def html_judul_bagian(rubrik, judul, lead=""):
    lead_html = f"<p class='kj-lead'>{lead}</p>" if lead else ""
    return f"<div class='kj-rubrik'>{rubrik}</div><h2 class='kj-h2'>{judul}</h2>{lead_html}"


def html_confusion(cm):
    (tn, fp), (fn, tp) = cm
    return f"""
<table class="kj-cm">
  <tr><th></th><th>Diprediksi biasa</th><th>Diprediksi clickbait</th></tr>
  <tr><th>Aslinya biasa</th><td class="benar">{tn:,}</td><td class="salah">{fp:,}</td></tr>
  <tr><th>Aslinya clickbait</th><td class="salah">{fn:,}</td><td class="benar">{tp:,}</td></tr>
</table>""".replace(",", ".")


def html_chips(daftar, kelas):
    if not daftar:
        return ""
    maks = max(abs(b) for _, b in daftar) or 1
    chips = "".join(
        f"<span class='kj-chip {kelas}' style='font-size:{0.9 + 0.8 * abs(b) / maks:.2f}rem'>{html.escape(k)}</span>"
        for k, b in daftar)
    return f"<div class='kj-chips'>{chips}</div>"


def html_footer():
    return f"""
<div class="kj-footer">
  <div><b>{NAMA_SITUS}</b><br>Project UAS Machine Learning, Universitas Tarumanagara</div>
  <div>Dataset: CLICK-ID (William &amp; Sari, 2020)<br>Model: Naive Bayes, Logistic Regression, SVM</div>
</div>"""


# main
st.markdown(CSS, unsafe_allow_html=True)

models = load_models()
metrics = load_json("metrics.json")
top_words = load_json("top_words.json")
info = load_json("info.json") or {}

st.markdown(html_masthead(), unsafe_allow_html=True)

if not models:
    st.error("File model tidak ditemukan. Taruh folder `model/` hasil Google Colab "
             "di folder yang sama dengan `app.py`, lalu muat ulang halaman.")
    st.stop()

daftar_model = list(models.keys())
model_terbaik = info.get("best_model", daftar_model[0])
if model_terbaik not in daftar_model:
    model_terbaik = daftar_model[0]

if "pilih_model" not in st.session_state:
    st.session_state["pilih_model"] = model_terbaik

tab_cek, tab_banding, tab_banyak, tab_pemicu, tab_tentang = st.tabs(
    ["Cek Judul", "Perbandingan Model", "Cek Banyak Judul", "Kata Pemicu", "Tentang"])


def isi_contoh(teks):
    st.session_state["judul"] = teks


# tab cek judul
with tab_cek:
    kiri, kanan = st.columns([2, 1], gap="large")

    with kanan:
        st.markdown("<div class='kj-h3'>Coba judul contoh</div>", unsafe_allow_html=True)
        with st.container(key="arsip"):
            for i, contoh in enumerate(CONTOH_JUDUL):
                st.button(contoh, key=f"contoh_{i}", on_click=isi_contoh, args=(contoh,))
        st.selectbox("Model yang dipakai", daftar_model, key="pilih_model",
                     help=f"Model terbaik hasil eksperimen: {model_terbaik}")
        st.markdown(
            "<div class='kj-catatan'><b>Cara membaca hasil.</b> Kata bertanda merah mendorong judul ke arah "
            "clickbait, kata bertanda hijau mendorong ke arah berita biasa. Model hanya menilai gaya judul, "
            "bukan kebenaran isi berita.</div>", unsafe_allow_html=True)

    with kiri:
        st.markdown(html_judul_bagian(
            "Cek judul", "Judul ini clickbait atau bukan?",
            "Tempel judul berita dari portal mana pun. Model akan menilai gaya penulisannya "
            "dan menandai kata yang memancing klik."), unsafe_allow_html=True)
        judul = st.text_area("Judul berita", key="judul", height=100,
                             placeholder="Contoh: Viral! Ternyata Ini Penyebab Jalanan Jakarta Macet Parah")
        cek = st.button("Cek judul", type="primary")

        model = models[st.session_state["pilih_model"]]
        if cek:
            teks = (judul or "").strip()
            token = tokenize(clean_text(teks))
            vocab = kosakata_kata(model)
            dikenal = [t for t in token if t in vocab]

            if not teks:
                st.warning("Kolom judul masih kosong. Ketik judul berita atau pilih judul contoh di samping.")
            elif len(teks.split()) < 3:
                st.warning("Judul terlalu pendek. Masukkan judul berita lengkap, minimal 3 kata.")
            else:
                p = float(prediksi(model, [teks])[0])
                bobot = top_words["unigram_weights"] if top_words else None
                st.markdown(html_artikel(teks, p, st.session_state["pilih_model"], bobot),
                            unsafe_allow_html=True)

                if not dikenal:
                    st.error("Tidak ada kata di judul ini yang dikenali model, jadi hasilnya tidak bisa dipercaya. "
                             "Coba judul berita berbahasa Indonesia yang baku.")
                elif len(dikenal) / len(token) < 0.5:
                    st.warning(f"Hanya {len(dikenal)} dari {len(token)} kata yang dikenali model "
                               "(mungkin bahasa gaul, salah ketik, atau bukan judul berita). Hasil kurang bisa dipercaya.")
                if BATAS_RAGU[0] <= p <= BATAS_RAGU[1]:
                    st.info("Model kurang yakin dengan judul ini karena peluangnya mendekati 50%.")

                semua = {nama: float(prediksi(m, [teks])[0]) for nama, m in models.items()}
                if max(semua.values()) - min(semua.values()) > 0.5:
                    st.warning("Ketiga model tidak sepakat soal judul ini. Perlakukan hasilnya dengan hati-hati.")

                with st.expander("Lihat hasil ketiga model"):
                    tabel = pd.DataFrame({
                        "Model": list(semua.keys()),
                        "Peluang clickbait": [persen(v) for v in semua.values()],
                        "Prediksi": ["Clickbait" if v >= 0.5 else "Bukan clickbait" for v in semua.values()],
                    })
                    st.dataframe(tabel, hide_index=True)


# tab perbandingan
with tab_banding:
    st.markdown(html_judul_bagian(
        "Perbandingan model", "Seberapa akurat ketiga model?",
        f"Ketiga model diuji pada {info.get('n_test', '-'):,} judul yang tidak dipakai saat pelatihan "
        f"(dari total {info.get('n_total', '-'):,} judul).".replace(",", ".")), unsafe_allow_html=True)
    if not metrics:
        st.warning("File `model/metrics.json` tidak ditemukan. Jalankan ulang notebook Colab sampai bagian simpan model.")
    else:
        tabel = pd.DataFrame(metrics).T
        kolom_skor = ["accuracy", "precision", "recall", "f1"]
        skor = tabel[kolom_skor].astype(float).sort_values("f1", ascending=False)
        skor_tampil = skor.rename(columns={"accuracy": "Accuracy", "precision": "Precision",
                                           "recall": "Recall", "f1": "F1-score"})
        juara = skor.index[0]

        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            f1_juara = f"{skor.loc[juara, 'f1']:.4f}".replace(".", ",")
            st.markdown(f"""
<div class="kj-juara">
  <div class="kj-rubrik" style="margin-top:0">Model terbaik</div>
  <div class="kj-h3" style="border:none;margin:2px 0 8px">{juara}</div>
  <div class="angka">{f1_juara}</div>
  <div class="kj-lead" style="margin:4px 0 0">F1-score pada data uji</div>
</div>""", unsafe_allow_html=True)
            st.caption("F1-score dipakai sebagai patokan utama karena jumlah judul clickbait dan "
                       "berita biasa tidak seimbang.")
        with c2:
            st.dataframe(skor_tampil.style.format("{:.4f}").highlight_max(axis=0, color="#E3F1E9"))
            st.bar_chart(skor_tampil, stack=False,
                         color=["#123C8C", "#5B8DEF", "#D7262E", "#1E7B4F"])

        st.markdown("<div class='kj-h3'>Di mana model salah tebak?</div>", unsafe_allow_html=True)
        kolom = st.columns(len(skor.index), gap="medium")
        for k, nama in zip(kolom, skor.index):
            with k:
                st.markdown(f"**{nama}**")
                st.markdown(html_confusion(metrics[nama]["confusion_matrix"]), unsafe_allow_html=True)
                bp = metrics[nama].get("best_params") or {}
                param = ", ".join(f"{p.split('__')[-1]} = {v}" for p, v in bp.items())
                cv_f1 = str(metrics[nama].get("cv_f1", "-")).replace(".", ",")
                st.caption(f"Parameter terbaik: {param} | F1 validasi silang: {cv_f1}")


# tab cek banyak (csv)
with tab_banyak:
    st.markdown(html_judul_bagian(
        "Cek banyak judul", "Periksa satu daftar judul sekaligus",
        "Unggah file CSV berisi judul berita, pilih kolom judulnya, lalu unduh hasilnya. "
        f"Model yang dipakai: {st.session_state['pilih_model']} (bisa diganti di tab Cek Judul)."),
        unsafe_allow_html=True)
    file = st.file_uploader("Pilih file CSV", type=["csv"])
    if file is not None:
        try:
            data = pd.read_csv(file, sep=None, engine="python")
        except Exception as e:
            st.error(f"File tidak bisa dibaca sebagai CSV: {e}")
            data = None
        if data is not None:
            st.dataframe(data.head(), hide_index=True)
            kolom_judul = st.selectbox("Kolom yang berisi judul", data.columns)
            if st.button("Periksa semua judul", type="primary"):
                model = models[st.session_state["pilih_model"]]
                judul_list = data[kolom_judul].fillna("").astype(str).tolist()
                peluang = prediksi(model, judul_list)
                hasil = data.copy()
                hasil["peluang_clickbait_%"] = (peluang * 100).round(1)
                hasil["prediksi"] = ["Clickbait" if x >= 0.5 else "Bukan clickbait" for x in peluang]

                n_cb = int((peluang >= 0.5).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Total judul", f"{len(hasil):,}".replace(",", "."))
                c2.metric("Clickbait", f"{n_cb:,}".replace(",", "."))
                c3.metric("Persentase clickbait", persen(n_cb / max(len(hasil), 1)))

                st.dataframe(hasil, hide_index=True)
                st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_deteksi_clickbait.csv", mime="text/csv")


# tab kata pemicu
with tab_pemicu:
    st.markdown(html_judul_bagian(
        "Kata pemicu", "Kata apa yang membuat judul terasa clickbait?",
        "Daftar ini diambil dari bobot model Logistic Regression. Semakin besar tulisannya, "
        "semakin kuat kata itu mendorong prediksi."), unsafe_allow_html=True)
    if not top_words:
        st.warning("File `model/top_words.json` tidak ditemukan. Jalankan ulang notebook Colab sampai bagian simpan model.")
    else:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("<div class='kj-h3'>Pemicu clickbait</div>", unsafe_allow_html=True)
            st.markdown(html_chips(top_words["clickbait"], "cb"), unsafe_allow_html=True)
            cb = pd.DataFrame(top_words["clickbait"], columns=["kata", "bobot"]).set_index("kata")
            st.bar_chart(cb, horizontal=True, color="#D7262E")
        with c2:
            st.markdown("<div class='kj-h3'>Penanda berita biasa</div>", unsafe_allow_html=True)
            st.markdown(html_chips(top_words["non_clickbait"], "non"), unsafe_allow_html=True)
            non = pd.DataFrame(top_words["non_clickbait"], columns=["kata", "bobot"])
            non["bobot"] = non["bobot"].abs()
            st.bar_chart(non.set_index("kata"), horizontal=True, color="#1E7B4F")


# tab tentang
with tab_tentang:
    st.markdown(html_judul_bagian(
        "Tentang", f"Tentang {NAMA_SITUS}",
        "Aplikasi ini membantu pembaca dan penulis berita mengecek apakah sebuah judul ditulis untuk memancing klik."), unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        st.markdown(f"""
**Apa itu clickbait?** Judul yang sengaja dibuat untuk memancing rasa penasaran agar pembaca mengeklik,
sering kali dengan kata berlebihan seperti *"Viral!"*, *"Ternyata Ini..."*, atau *"Bikin Melongo"*.

**Data.** Model dilatih dengan dataset CLICK-ID (William & Sari, 2020), berisi judul berita dari
12 portal berita online Indonesia. Setelah judul ganda dihapus, tersisa {info.get('n_total', '±15.000')} judul:
{info.get('n_clickbait', '-')} clickbait dan {info.get('n_non_clickbait', '-')} berita biasa.

**Metode.** Judul diubah menjadi angka dengan TF-IDF kata dan karakter, lalu diklasifikasi dengan
Naive Bayes, Logistic Regression, dan SVM. Parameter tiap model dipilih dengan GridSearchCV 5-fold.

**Keterbatasan.** Model hanya membaca judul, bukan isi berita. Model dilatih dengan judul berita formal,
sehingga kurang akurat untuk bahasa gaul, salah ketik, bahasa asing, atau teks yang bukan judul berita.
""")
    with c2:
        st.markdown("<div class='kj-h3'>Tim penyusun</div>", unsafe_allow_html=True)
        for nama, nim in ANGGOTA:
            st.markdown(f"**{nama}**  \n{nim}")

st.markdown(html_footer(), unsafe_allow_html=True)
