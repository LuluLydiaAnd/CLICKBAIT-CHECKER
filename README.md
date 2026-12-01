# Clickbait Checker

Clickbait Checker adalah aplikasi web untuk mendeteksi judul berita clickbait berbahasa Indonesia. Tempel judul berita, dan aplikasi akan memberi tahu seberapa besar peluang judul itu ditulis sekadar untuk memancing klik, lengkap dengan penanda kata mana yang paling memengaruhi hasilnya.
Project ini dibuat untuk memenuhi UAS mata kuliah Machine Learning, Universitas Tarumanagara.


---

## Isi

- [Fungsi Aplikasi](#fungsi-aplikasi)
- [Fitur](#fitur)
- [Cara Menjalankan](#cara-menjalankan)
- [Cara Kerja](#cara-kerja)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Struktur Project](#struktur-project)
- [Training Ulang Model](#training-ulang-model-opsional)
- [Keterbatasan](#keterbatasan)
- [Anggota Kelompok](#anggota-kelompok)

---

## Fungsi Aplikasi

Judul clickbait biasanya dibuat untuk memancing rasa penasaran, misalnya dengan kata seperti *"Viral!"*, *"Ternyata Ini..."*, atau *"Bikin Melongo"*. Isi beritanya sering tidak sebanding dengan judulnya.

Aplikasi ini membantu dua jenis pengguna:

- **Pembaca**, untuk mengecek judul sebelum memutuskan mengeklik.
- **Penulis atau editor berita**, untuk mengecek apakah judul buatannya terlalu "memancing".

Aplikasi hanya menilai **gaya penulisan judul**, bukan benar atau tidaknya isi berita.

## Fitur

| Tab | Kegunaan |
|---|---|
| **Cek Judul** | Masukkan satu judul, lalu lihat prediksi, peluang clickbait, dan kata yang ditandai merah (mendorong ke clickbait) atau hijau (mendorong ke berita biasa). Tersedia juga beberapa judul contoh. |
| **Perbandingan Model** | Perbandingan akurasi, precision, recall, dan F1-score dari ketiga model, plus confusion matrix masing-masing. |
| **Cek Banyak Judul** | Upload file CSV berisi daftar judul, pilih kolomnya, lalu unduh hasil prediksinya dalam bentuk CSV. |
| **Kata Pemicu** | Daftar kata yang paling kuat mendorong judul menjadi clickbait, dan kata yang menandai berita biasa. |
| **Tentang** | Penjelasan singkat soal data, metode, dan keterbatasan model. |

Beberapa hal yang sudah ditangani aplikasi:

- Peringatan kalau judul terlalu pendek (kurang dari 3 kata).
- Peringatan kalau banyak kata di judul tidak dikenali model (misalnya bahasa gaul atau salah ketik).
- Peringatan kalau model ragu (peluang di kisaran 40-60%) atau kalau ketiga model tidak sepakat.

## Cara Menjalankan

### 1. Persiapan

Pastikan Python sudah terpasang. Disarankan pakai virtual environment supaya library tidak bentrok dengan project lain.

### 2. Ambil project

```bash
git clone https://github.com/LuluLydiaAnd/CLICKBAIT-CHECKER.git
cd CLICKBAIT-CHECKER
```

### 3. Install library

```bash
pip install -r requirements.txt
```

> Versi `scikit-learn` sengaja dikunci ke **1.6.1** karena model `.pkl` dilatih dengan versi itu. Versi yang berbeda bisa memunculkan warning atau error saat model dimuat.

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser, biasanya di `http://localhost:8501`.

Kalau muncul error *"streamlit is not recognized"*, jalankan lewat Python:

```bash
python -m streamlit run app.py
```

### Kalau ada masalah

| Masalah | Penyebab dan solusi |
|---|---|
| "File model tidak ditemukan" | Folder `model/` belum ada atau salah tempat. Pastikan folder itu berada sejajar dengan `app.py`. |
| Warning soal versi scikit-learn | Versi library berbeda dari saat training. Install ulang dengan `pip install scikit-learn==1.6.1`. |
| Tema aplikasi tidak sesuai | File `config.toml` harus berada di folder `.streamlit/`. |

## Cara Kerja

```
Judul berita
    -> Pembersihan teks (huruf kecil, hapus link dan simbol, tanda ! dan ? dipertahankan)
    -> TF-IDF kata (unigram + bigram) digabung TF-IDF karakter (n-gram 2-5)
    -> Klasifikasi: Naive Bayes / Logistic Regression / SVM
    -> Peluang clickbait + penanda kata
```

**Dataset.** [CLICK-ID](https://huggingface.co/datasets/manandey/id_clickbait) (William & Sari, 2020), berisi judul berita dari 12 portal berita online Indonesia. Setelah judul ganda dihapus, tersisa **14.970 judul**: 6.279 clickbait dan 8.691 berita biasa. Data dibagi 80% untuk training (11.976) dan 20% untuk testing (2.994) dengan proporsi kelas yang sama.

**Preprocessing.** Tanda `!` dan `?` sengaja tidak dibuang dan dihitung sebagai token tersendiri, karena keduanya sering jadi ciri judul clickbait. Fungsi pembersihan ada di `preprocessing.py` dan dipakai **sama persis** saat training dan saat prediksi di aplikasi.

**Model.** Tiga algoritma dibandingkan, masing-masing dituning dengan GridSearchCV 5-fold dengan F1-score sebagai patokan:

- Multinomial Naive Bayes (baseline)
- Logistic Regression
- SVM (LinearSVC dengan kalibrasi probabilitas)

**Penanda kata.** Warna merah/hijau pada judul diambil dari bobot (koefisien) Logistic Regression. Bobot positif mendorong ke clickbait, bobot negatif mendorong ke berita biasa.

## Hasil Evaluasi

Dihitung pada 2.994 judul data uji yang tidak dipakai saat training.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Naive Bayes | 0,7592 | 0,7159 | 0,7062 | 0,7110 |
| **Logistic Regression** | 0,7963 | 0,7639 | 0,7444 | **0,7540** |
| SVM | **0,8013** | **0,7959** | 0,7078 | 0,7493 |

Logistic Regression dipilih sebagai model default karena F1-score tertingginya. F1 dipakai sebagai patokan utama karena jumlah judul clickbait dan berita biasa tidak seimbang. SVM unggul di accuracy dan precision, tapi recall-nya lebih rendah, artinya lebih banyak judul clickbait yang lolos.

## Struktur Project

```
CLICKBAIT-CHECKER/
├── .streamlit/
│   └── config.toml                  # tema aplikasi
├── model/
│   ├── logistic_regression.pkl      # model terlatih
│   ├── naive_bayes.pkl
│   ├── svm.pkl
│   ├── metrics.json                 # hasil evaluasi (tab Perbandingan Model)
│   ├── top_words.json               # bobot kata (tab Kata Pemicu + penanda warna)
│   └── info.json                    # info dataset, versi library, model terbaik
├── app.py                           # aplikasi Streamlit
├── preprocessing.py                 # fungsi pembersihan teks (dipakai training dan app)
├── notebook_clickbait_colab.ipynb   # notebook training dan evaluasi
├── requirements.txt
└── README.md
```

## Training Ulang Model

Folder `model/` sudah berisi model yang siap dipakai, jadi langkah ini hanya perlu kalau ingin melatih ulang dari awal.

1. Buka [Google Colab](https://colab.research.google.com), pilih **File > Upload notebook**, lalu pilih `notebook_clickbait_colab.ipynb`.
2. Di bagian 2 (Load dataset), biarkan `SUMBER_DATA` di `huggingface`.
3. Pilih **Runtime > Run all** dan tunggu selesai (sekitar 5-15 menit).
4. Di akhir notebook, file `hasil_model.zip` akan terunduh otomatis. Kalau tidak, ambil dari panel Files (ikon folder) di sebelah kiri Colab.
5. Ekstrak `hasil_model.zip`, lalu ganti folder `model/` di project ini dengan hasil ekstraknya.
6. Jalankan aplikasi seperti biasa dengan `streamlit run app.py`.

> Kalau mengubah `preprocessing.py`, model harus dilatih ulang. Fungsi itu harus sama persis antara training dan prediksi.

## Keterbatasan

- Model hanya membaca **judul**, bukan isi berita.
- Model dilatih dengan judul berita formal, jadi kurang akurat untuk bahasa gaul, salah ketik, bahasa asing, atau teks yang bukan judul berita.
- Akurasi sekitar 80%, jadi hasilnya sebaiknya dipakai sebagai bahan pertimbangan, bukan keputusan akhir.
- Dataset berasal dari tahun 2020, jadi gaya clickbait yang lebih baru mungkin belum terwakili.

## Anggota Kelompok 3

| NIM | Nama |
|---|---|
| 535250061 | Lulu Lydia Andrean |
| 535250066 | Meisa Putri Nadira |
| 535250074 | Stesa Aurel Titania |

---

Dataset: CLICK-ID (Indonesian Clickbait Headlines), William & Sari (2020).
Sumber : 
- https://huggingface.co/datasets/manandey/id_clickbait
- https://data.mendeley.com/datasets/k42j7x2kpn/1
