"""
preprocessing.py
Modul preprocessing teks untuk proyek klasifikasi sentimen
"Program Sekolah Rakyat" (komentar YouTube).

Modul ini dipakai di DUA tempat supaya hasilnya sama persis:
  1) notebook Google Colab (pelatihan dan evaluasi model)
  2) aplikasi Streamlit (prediksi komentar baru)
"""
import os
import re

# ---------------------------------------------------------------------------
# 1. Pola regex
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
# Rentang unicode emoji, simbol, dan penyambung emoji
EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"   # bendera
    "\U0001F300-\U0001FAFF"   # emoji utama (wajah, benda, hewan, dll.)
    "\U00002600-\U000027BF"   # simbol dan dingbat
    "\U00002300-\U000023FF"   # simbol teknis
    "\U00002B00-\U00002BFF"   # panah dan bintang
    "\U0000FE00-\U0000FE0F"   # variation selector
    "\U0000200D"              # zero width joiner
    "\U000020E3"              # keycap
    "]+",
    flags=re.UNICODE,
)
HURUF_BERULANG_RE = re.compile(r"(.)\1{2,}")   # "bagusssss" -> "bagus"

# ---------------------------------------------------------------------------
# 2. Kamus normalisasi kata tidak baku (slang/singkatan) -> kata baku
# ---------------------------------------------------------------------------
KAMUS_BAKU = {
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "dr": "dari", "dri": "dari",
    "drpd": "daripada", "utk": "untuk", "untk": "untuk", "tuk": "untuk",
    "krn": "karena", "karna": "karena", "krna": "karena",
    "tdk": "tidak", "tak": "tidak", "gak": "tidak", "ga": "tidak", "nggak": "tidak",
    "ngga": "tidak", "gk": "tidak", "enggak": "tidak", "engga": "tidak",
    "sdh": "sudah", "udah": "sudah", "udh": "sudah", "blm": "belum", "msh": "masih",
    "klo": "kalau", "kalo": "kalau", "kl": "kalau", "tp": "tapi", "jd": "jadi",
    "jg": "juga", "jgn": "jangan", "sy": "saya", "sya": "saya", "aku": "saya",
    "hrs": "harus", "hrsnya": "seharusnya", "lbh": "lebih", "bs": "bisa",
    "dpt": "dapat", "dlm": "dalam", "pd": "pada", "skrg": "sekarang",
    "bnyak": "banyak", "byk": "banyak", "bnyk": "banyak", "sj": "saja",
    "aja": "saja", "lg": "lagi", "org": "orang", "ortu": "orang tua",
    "mrk": "mereka", "gmn": "bagaimana", "gimana": "bagaimana",
    "emang": "memang", "bgt": "sangat", "banget": "sangat", "trus": "terus",
    "knp": "kenapa", "cuman": "cuma", "cm": "cuma", "pake": "pakai",
    "skolah": "sekolah", "sklh": "sekolah", "negri": "negeri",
    "geratis": "gratis", "pasilitas": "fasilitas", "bikin": "buat",
    "kayak": "seperti", "sprti": "seperti", "spt": "seperti", "gpp": "tidak apa apa",
}

# ---------------------------------------------------------------------------
# 3. Stopword
#    Daftar dasar: stopword bahasa Indonesia dari NLTK (disimpan di stopwords_id.txt).
#    Beberapa kata DIPERTAHANKAN karena membawa makna sentimen
#    (negasi, kontras, dan penilaian). Kata partikel informal ditambahkan.
# ---------------------------------------------------------------------------
KATA_DIPERTAHANKAN = {
    "tidak", "bukan", "belum", "jangan", "tanpa", "kurang",   # negasi
    "tapi", "tetapi", "namun",                                # kontras
    "baik", "harus", "sangat", "lebih", "kenapa", "mau",      # penilaian / sikap
}
STOPWORD_TAMBAHAN = {"nya", "sih", "deh", "dong", "lah", "kok", "nih", "tuh", "mah", "loh", "lho"}


def muat_stopwords(path=None):
    """Membaca stopwords_id.txt lalu menyesuaikannya (buang kata penting, tambah partikel)."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords_id.txt")
    with open(path, encoding="utf-8") as f:
        dasar = {baris.strip() for baris in f if baris.strip()}
    return (dasar - KATA_DIPERTAHANKAN) | STOPWORD_TAMBAHAN


STOPWORDS = muat_stopwords()

# ---------------------------------------------------------------------------
# 4. Fungsi per langkah (preprocessing machine learning klasik)
# ---------------------------------------------------------------------------
def case_folding(teks):
    return str(teks).lower()

def hapus_url(teks):
    return URL_RE.sub(" ", teks)

def hapus_mention(teks):
    return MENTION_RE.sub(" ", teks)

def hapus_hashtag(teks):
    return HASHTAG_RE.sub(" ", teks)

def hapus_emoji(teks):
    return EMOJI_RE.sub(" ", teks)

def hapus_angka_tanda_baca(teks):
    teks = re.sub(r"[^a-z\s]", " ", teks)          # sisakan huruf a-z dan spasi saja
    teks = HURUF_BERULANG_RE.sub(r"\1", teks)      # rapikan huruf berulang
    return re.sub(r"\s+", " ", teks).strip()

def tokenisasi(teks):
    return teks.split()

def normalisasi_kata(token):
    return [KAMUS_BAKU.get(t, t) for t in token]

def hapus_stopword(token):
    # kata satu huruf (sisa singkatan) juga dibuang
    return [t for t in token if t not in STOPWORDS and len(t) > 1]


def preprocess_klasik(teks, kembalikan_token=False):
    """Pipeline lengkap untuk machine learning klasik. Mengembalikan string (atau list token)."""
    teks = case_folding(teks)
    teks = hapus_url(teks)
    teks = hapus_mention(teks)
    teks = hapus_hashtag(teks)
    teks = hapus_emoji(teks)
    teks = hapus_angka_tanda_baca(teks)
    token = tokenisasi(teks)
    token = normalisasi_kata(token)
    # normalisasi bisa menghasilkan frasa (mis. "ortu" -> "orang tua"), pecah lagi
    token = " ".join(token).split()
    token = hapus_stopword(token)
    return token if kembalikan_token else " ".join(token)


def preprocess_langkah(teks):
    """Mengembalikan hasil SETIAP langkah (untuk ditampilkan sebagai contoh di notebook)."""
    langkah = {"0. Teks asli": str(teks)}
    t = case_folding(teks);        langkah["1. Case folding"] = t
    t = hapus_url(t);              langkah["2. Hapus URL"] = t
    t = hapus_mention(t);          langkah["3. Hapus mention"] = t
    t = hapus_hashtag(t);          langkah["4. Hapus hashtag"] = t
    t = hapus_emoji(t);            langkah["5. Hapus emoji"] = t
    t = hapus_angka_tanda_baca(t); langkah["6. Hapus angka & tanda baca"] = t
    tok = tokenisasi(t);           langkah["7. Tokenisasi"] = tok
    tok = " ".join(normalisasi_kata(tok)).split()
    langkah["8. Normalisasi kata tidak baku"] = tok
    tok = hapus_stopword(tok);     langkah["9. Hapus stopword"] = tok
    return langkah

# ---------------------------------------------------------------------------
# 5. Preprocessing MINIMAL untuk Transformer
#    Tokenizer model sudah menangani huruf besar/kecil, tanda baca, dan sub-kata,
#    jadi cukup merapikan hal-hal yang tidak dikenal model.
# ---------------------------------------------------------------------------
def preprocess_transformer(teks):
    import emoji   # diimpor di sini agar modul klasik tetap bisa dipakai tanpa library emoji
    teks = str(teks)
    teks = URL_RE.sub("HTTPURL", teks)        # penanda agar tidak dipecah acak
    teks = MENTION_RE.sub("@USER", teks)      # penanda agar tidak dipecah acak
    # emoji -> teks bahasa Indonesia (mis. 😢 -> "wajah menangis"), karena emoji membawa sentimen
    teks = emoji.demojize(teks, language="id", delimiters=(" ", " "))
    teks = teks.replace("_", " ")
    return re.sub(r"\s+", " ", teks).strip()
