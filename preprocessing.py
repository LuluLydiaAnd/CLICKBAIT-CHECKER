# preprocessing dipakai di colab (training) & di app.py (prediksi)
# jadi harus sama persis, jangan diubah salah satu aja
import re

# token kata + tanda ! dan ? dihitung sbg token sendiri
TOKEN_PATTERN = r"(?u)\b\w+\b|[!?]"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # hapus link
    text = re.sub(r"[^\w\s!?]", " ", text)          # hapus simbol kecuali ! ?
    text = re.sub(r"([!?])", r" \1 ", text)         # pisahin ! dan ?
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return re.findall(TOKEN_PATTERN, text)
