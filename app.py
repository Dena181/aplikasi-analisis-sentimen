
import streamlit as st
import pandas as pd
import torch
import re
import emoji
import nltk
import matplotlib.pyplot as plt

from wordcloud import WordCloud
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download

# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Analisis Sentimen IndoBERT",
    page_icon="📊",
    layout="wide"
)

MODEL_REPO = "dena12/model-sentimen-indobert"
DEVICE = torch.device("cpu")

LABEL_ORDER = ["Positif", "Netral", "Negatif"]

LABEL_COLORS = {
    "Positif": "#16A34A",
    "Netral": "#64748B",
    "Negatif": "#DC2626"
}

# =====================================================
# STYLE
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #F7F9FC;
}
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #172554;
}
.subtitle {
    color: #64748B;
    font-size: 15px;
}
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
.metric-label {
    color: #64748B;
    font-size: 14px;
}
.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: #172554;
}
.section-title {
    color: #172554;
    font-size: 22px;
    font-weight: 700;
}
div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD KAMUS NORMALISASI DARI HUGGING FACE
# =====================================================

@st.cache_resource
def load_normalizer():

    kamus_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="kamus_alay.csv"
    )

    kamus = pd.read_csv(kamus_path)

    normalize_dict = {}

    for _, row in kamus.dropna().iterrows():

        kata_alay = str(row["alay"]).lower()
        kata_baku = str(row["baku"]).lower()

        if kata_alay not in normalize_dict:
            normalize_dict[kata_alay] = kata_baku

    return normalize_dict

# =====================================================
# PREPROCESSING
# =====================================================

character = [
    '.', ',', ';', ':', '-,', '...', '..', '?', '!',
    '(', ')', '[', ']', '{', '}', '<', '>', '"', '/',
    '\\', "'", '#', '-', '@'
] + list(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)

def repeatcharClean(text):

    for char in character:

        charac_long = 5

        while charac_long > 2:

            repeated = char * charac_long

            text = text.replace(repeated, char)

            charac_long -= 1

    return text

def clean_review(text):

    text = str(text).lower()

    text = re.sub(r'\n', ' ', text)

    text = emoji.demojize(text)

    text = re.sub(r':[A-Za-z_-]+:', ' ', text)

    text = re.sub(
        r"([xX;:]'?[dDpPvVoO3)(])",
        ' ',
        text
    )

    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )

    text = re.sub(
        r"@[^\s]+[\s]?",
        ' ',
        text
    )

    text = re.sub(
        r'#(\S+)',
        r'\1',
        text
    )

    text = re.sub(
        r'[^a-zA-Z,.?!]+',
        ' ',
        text
    )

    text = re.sub(
        r'[^\w\s]',
        '',
        text
    )

    text = repeatcharClean(text)

    text = re.sub(r'[ ]+', ' ', text)

    return text.strip()

def normalize_review(text):

    normalize_dict = load_normalizer()

    try:
        tokens = word_tokenize(text)

    except LookupError:

        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

        tokens = word_tokenize(text)

    tokens = [
        normalize_dict[token]
        if token in normalize_dict
        else token
        for token in tokens
    ]

    return " ".join(tokens)

def preprocess_text(text):

    cleaned = clean_review(text)

    normalized = normalize_review(cleaned)

    return normalized

# =====================================================
# LOAD MODEL DARI HUGGING FACE
# =====================================================

@st.cache_resource
def load_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_REPO
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO
    )

    model.to(DEVICE)

    model.eval()

    return model, tokenizer

try:

    with st.spinner("Memuat model IndoBERT..."):

        model, tokenizer = load_model()

        normalize_dict = load_normalizer()

    MODEL_READY = True

except Exception as e:

    st.error(f"Gagal memuat model: {e}")

    st.info(
        "Pastikan repository Hugging Face bersifat Public "
        "dan seluruh file model sudah tersedia."
    )

    st.stop()

# =====================================================
# MAPPING LABEL
# =====================================================

def get_label(index):

    id2label = model.config.id2label

    label = id2label.get(
        index,
        id2label.get(str(index), "")
    )

    label = str(label).lower()

    label_mapping = {
        "positive": "Positif",
        "neutral": "Netral",
        "negative": "Negatif"
    }

    if label in label_mapping:
        return label_mapping[label]

    # Mapping sesuai urutan label training:
    # 0 = Positive, 1 = Neutral, 2 = Negative
    fallback_mapping = {
        0: "Positif",
        1: "Netral",
        2: "Negatif"
    }

    return fallback_mapping.get(index, label)

# =====================================================
# PREDIKSI SATU TEKS
# =====================================================

def predict_text(text):

    processed = preprocess_text(text)

    if not processed:
        raise ValueError("Teks tidak boleh kosong.")

    inputs = tokenizer(
        processed,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    scores = {}

    for index, probability in enumerate(probabilities):

        label = get_label(index)

        scores[label] = float(probability.item()) * 100

    prediction = max(
        scores,
        key=scores.get
    )

    return prediction, scores, processed

# =====================================================
# PREDIKSI BANYAK TEKS
# =====================================================

def predict_batch(texts):

    results = []

    progress = st.progress(0)

    status = st.empty()

    total = len(texts)

    batch_size = 4

    for start in range(0, total, batch_size):

        batch_texts = texts[
            start:start + batch_size
        ]

        processed_texts = [
            preprocess_text(str(text))
            for text in batch_texts
        ]

        inputs = tokenizer(
            processed_texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

        for i, probs in enumerate(probabilities):

            scores = {}

            for index, probability in enumerate(probs):

                label = get_label(index)

                scores[label] = (
                    float(probability.item()) * 100
                )

            prediction = max(
                scores,
                key=scores.get
            )

            results.append({
                "Teks": batch_texts[i],
                "Teks Preprocessing": processed_texts[i],
                "Sentimen": prediction,
                "Confidence": round(
                    scores[prediction], 2
                ),
                "Positif (%)": round(
                    scores.get("Positif", 0), 2
                ),
                "Netral (%)": round(
                    scores.get("Netral", 0), 2
                ),
                "Negatif (%)": round(
                    scores.get("Negatif", 0), 2
                )
            })

        completed = min(
            start + batch_size,
            total
        )

        progress.progress(completed / total)

        status.write(
            f"Memproses {completed} dari {total} ulasan..."
        )

    status.success("Semua prediksi berhasil!")

    progress.empty()

    return pd.DataFrame(results)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("📊 IndoBERT Sentiment")

st.sidebar.caption(
    "Aplikasi Analisis Sentimen Bahasa Indonesia"
)

page = st.sidebar.radio(
    "MENU UTAMA",
    [
        "Dashboard",
        "Prediksi Teks",
        "Batch Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.info("Model: IndoBERT Fine-Tuning")

st.sidebar.caption("Perangkat: CPU")

# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard Analisis Sentimen</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Ringkasan hasil analisis ulasan menggunakan IndoBERT.</div>',
        unsafe_allow_html=True
    )

    if "batch_results" not in st.session_state:

        st.info(
            "Belum ada hasil analisis. "
            "Silakan buka menu Batch Prediction "
            "dan unggah dataset terlebih dahulu."
        )

        st.stop()

    df = st.session_state["batch_results"]

    total = len(df)

    positive = (df["Sentimen"] == "Positif").sum()

    neutral = (df["Sentimen"] == "Netral").sum()

    negative = (df["Sentimen"] == "Negatif").sum()

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Total Ulasan", total, "#172554"),
        (c2, "Positif", positive, "#16A34A"),
        (c3, "Netral", neutral, "#64748B"),
        (c4, "Negatif", negative, "#DC2626")
    ]

    for col, label, value, color in metrics:

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value" style="color:{color}">
                        {value:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    st.markdown(
        '<div class="section-title">Distribusi Sentimen</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    sentiment_counts = (
        df["Sentimen"]
        .value_counts()
        .reindex(
            LABEL_ORDER,
            fill_value=0
        )
    )

    with col1:

        st.subheader("Pie Chart")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            sentiment_counts.values,
            labels=sentiment_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Bar Chart")

        st.bar_chart(sentiment_counts)

    st.divider()

    st.markdown(
        '<div class="section-title">WordCloud Ulasan</div>',
        unsafe_allow_html=True
    )

    word_col1, word_col2, word_col3 = st.columns(3)

    for col, sentiment in zip(
        [word_col1, word_col2, word_col3],
        LABEL_ORDER
    ):

        with col:

            st.subheader(sentiment)

            texts = df.loc[
                df["Sentimen"] == sentiment,
                "Teks Preprocessing"
            ].dropna()

            combined_text = " ".join(
                texts.astype(str)
            )

            if combined_text.strip():

                wc = WordCloud(
                    width=600,
                    height=400,
                    background_color="white",
                    collocations=False
                ).generate(combined_text)

                fig, ax = plt.subplots(figsize=(5, 3))

                ax.imshow(
                    wc,
                    interpolation="bilinear"
                )

                ax.axis("off")

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    f"Belum ada ulasan {sentiment.lower()}."
                )

# =====================================================
# PREDIKSI TEKS TUNGGAL
# =====================================================

elif page == "Prediksi Teks":

    st.markdown(
        '<div class="main-title">Prediksi Sentimen Teks</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        "Masukkan satu ulasan untuk mengetahui sentimennya."
    )

    text_input = st.text_area(
        "Masukkan ulasan:",
        placeholder="Contoh: Pelayanannya bagus dan pengirimannya cepat...",
        height=150
    )

    if st.button(
        "🔍 Analisis Sentimen",
        type="primary"
    ):

        if not text_input.strip():

            st.warning(
                "Silakan masukkan teks terlebih dahulu."
            )

        else:

            try:

                with st.spinner("Sedang menganalisis teks..."):

                    prediction, scores, processed = predict_text(
                        text_input
                    )

                st.divider()

                st.subheader("Hasil Prediksi")

                color = LABEL_COLORS[prediction]

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Hasil Sentimen</div>
                        <div class="metric-value" style="color:{color}">
                            {prediction}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                st.subheader("Confidence Score")

                for label in LABEL_ORDER:

                    score = scores[label]

                    st.write(
                        f"**{label}: {score:.2f}%**"
                    )

                    st.progress(
                        min(score / 100, 1.0)
                    )

                with st.expander("Lihat hasil preprocessing"):

                    st.write(processed)

            except Exception as e:

                st.error(f"Terjadi kesalahan: {e}")

# =====================================================
# BATCH PREDICTION
# =====================================================

elif page == "Batch Prediction":

    st.markdown(
        '<div class="main-title">Batch Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        "Unggah file CSV atau Excel untuk menganalisis banyak ulasan sekaligus."
    )

    uploaded_file = st.file_uploader(
        "Upload dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                uploaded_df = pd.read_csv(uploaded_file)

            else:

                uploaded_df = pd.read_excel(uploaded_file)

            if uploaded_df.empty:

                st.error("File tidak memiliki data.")

                st.stop()

            if len(uploaded_df.columns) == 0:

                st.error("File tidak memiliki kolom.")

                st.stop()

            st.success(
                f"File berhasil dibaca: {len(uploaded_df)} baris."
            )

            st.subheader("Preview Dataset")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            text_column = st.selectbox(
                "Pilih kolom yang berisi ulasan:",
                options=list(uploaded_df.columns),
                index=(
                    list(uploaded_df.columns).index("review_text")
                    if "review_text" in uploaded_df.columns
                    else 0
                )
            )

            if st.button(
                "🚀 Mulai Prediksi",
                type="primary"
            ):

                texts = uploaded_df[text_column]

                valid_mask = (
                    texts.notna()
                    & texts.astype(str).str.strip().ne("")
                )

                valid_df = uploaded_df.loc[
                    valid_mask
                ].copy()

                invalid_count = (
                    len(uploaded_df) - len(valid_df)
                )

                if valid_df.empty:

                    st.error(
                        "Tidak ada ulasan valid untuk dianalisis."
                    )

                else:

                    with st.spinner(
                        "Memproses seluruh ulasan..."
                    ):

                        result_df = predict_batch(
                            valid_df[text_column].astype(str).tolist()
                        )

                    original_df = valid_df.reset_index(drop=True)

                    result_df["Teks"] = (
                        original_df[text_column].astype(str).values
                    )

                    result_df = pd.concat(
                        [
                            original_df,
                            result_df.drop(columns=["Teks"])
                        ],
                        axis=1
                    )

                    st.session_state["batch_results"] = result_df

                    st.success(
                        f"Berhasil menganalisis {len(result_df)} ulasan."
                    )

                    if invalid_count > 0:

                        st.warning(
                            f"{invalid_count} baris kosong dilewati."
                        )

                    st.subheader("Preview Hasil Prediksi")

                    st.dataframe(
                        result_df.head(20),
                        use_container_width=True
                    )

                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        label="⬇️ Download Hasil (CSV)",
                        data=csv_data,
                        file_name="hasil_analisis_sentimen.csv",
                        mime="text/csv",
                        type="primary"
                    )

                    st.info(
                        "Buka menu Dashboard untuk melihat grafik dan WordCloud hasil analisis."
                    )

        except Exception as e:

            st.error(f"File gagal diproses: {e}")