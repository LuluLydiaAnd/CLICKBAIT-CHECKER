"""
preprocessing.py
Fungsi pembersihan teks yang dipakai SAMA PERSIS di Google Colab (training)
dan di aplikasi Streamlit (prediksi). Jangan ubah salah satunya saja.
"""
import re

# Pola token untuk TfidfVectorizer:
# - \b\w+\b  -> kata biasa (huruf/angka)
# - [!?]     -> tanda seru & tanda tanya dianggap "kata" sendiri,
#               karena sering jadi ciri khas judul clickbait.
TOKEN_PATTERN = r"(?u)\b\w+\b|[!?]"


def clean_text(text):
    """Membersihkan satu judul berita."""
    text = str(text).lower()                           # huruf kecil semua
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # hapus link
    text = re.sub(r"[^\w\s!?]", " ", text)             # hapus simbol, KECUALI ! dan ?
    text = re.sub(r"([!?])", r" \1 ", text)            # pisahkan ! dan ? jadi token sendiri
    text = re.sub(r"\s+", " ", text).strip()           # rapikan spasi
    return text


def tokenize(text):
    """Memecah teks yang sudah dibersihkan menjadi token (sama dengan TF-IDF kata)."""
    return re.findall(TOKEN_PATTERN, text)
