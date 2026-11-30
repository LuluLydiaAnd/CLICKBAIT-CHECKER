# CLICKBAIT CHECKER - Project UAS Machine Learning

Aplikasi untuk mendeteksi judul berita clickbait berbahasa Indonesia, menggunakan Naive Bayes, Logistic Regression, dan SVM. 
Dataset: CLICK-ID (William & Sari, 2020).

## Anggota Kelompok 3 :

535250061 - Lulu Lydia Andrean

535250066 - Meisa Putri Nadira

535250074 - Stesa Aurel Titania

## Cara Menjalankan

1. Pastikan Python sudah terinstall.

2. Download atau clone repo ini:

```
git clone https://github.com/LuluLydiaAnd/CLICKBAIT-CHECKER.git
cd CLICKBAIT-CHECKER
```

3. Install library yang dibutuhkan:

```
pip install -r requirements.txt
```

4. Jalankan aplikasi:

```
streamlit run app.py
```

Aplikasi akan terbuka di browser.

Kalau muncul error "streamlit is not recognized", jalankan pakai `python -m streamlit run app.py`.

## Training Ulang Model (Opsional)

Folder `model/` sudah berisi model yang siap dipakai. Langkah ini hanya perlu kalau ingin melatih ulang model dari awal.

1. Buka https://colab.research.google.com, pilih File > Upload notebook, lalu pilih file `notebook_clickbait_colab.ipynb` dari repo ini.

2. Di bagian 2 (Load dataset), biarkan pilihan SUMBER_DATA di `huggingface`.

3. Pilih Runtime > Run all, lalu tunggu sampai selesai (sekitar 5-15 menit).

4. Di akhir notebook, file `hasil_model.zip` akan otomatis terdownload. Kalau tidak, ambil dari panel Files (ikon folder) di sebelah kiri Colab.

5. Ekstrak `hasil_model.zip`, lalu ganti folder `model/` di project ini dengan folder `model/` dari hasil ekstrak.

6. Jalankan aplikasi seperti biasa dengan `streamlit run app.py`.
