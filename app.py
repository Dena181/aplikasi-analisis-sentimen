
import streamlit as st
import pandas as pd
import torch
import re
import emoji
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
# STYLE WEBSITE
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(135deg, #172B56, #1D4E7E);
    padding: 32px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #D4DDEA;
    font-size: 15px;
    margin-bottom: 0;
}

.section-card {
    background: white;
    border: 1px solid #E5E9F2;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 18px;
}

.section-title {
    color: #172554;
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-desc {
    color: #64748B;
    font-size: 13px;
    margin-bottom: 18px;
}

.metric-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: #172554;
    margin-top: 5px;
}

.result-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 25px;
    margin-top: 15px;
}

.result-label {
    color: #64748B;
    font-size: 13px;
}

.result-value {
    font-size: 30px;
    font-weight: 800;
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

div[data-testid="stFileUploader"] {
    background: white;
    border-radius: 10px;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5E9F2;
}

[data-testid="stSidebar"] h1 {
    color: #172554;
}

h2, h3 {
    color: #172554;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD KAMUS NORMALISASI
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

        normalize_dict.setdefault(
            kata_alay,
            kata_baku
        )

    return normalize_dict


# =====================================================
# PREPROCESSING
# =====================================================

def repeatcharClean(text):

    character = list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )

    for char in character:

        for n in (5, 4, 3):

            text = text.replace(
                char * n,
                char
            )

    return text


def clean_review(text):

    text = str(text).lower()

    text = re.sub(r'\n', ' ', text)

    text = emoji.demojize(text)

    text = re.sub(
        r':[A-Za-z_-]+:',
        ' ',
        text
    )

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

    tokens = word_tokenize(
        text,
        preserve_line=True
    )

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

    return cleaned, normalized


# =====================================================
# LOAD MODEL HUGGING FACE
# =====================================================

@st.cache_resource
def load_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_REPO,
        use_safetensors=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO
    )

    model.to(DEVICE)

    model.eval()

    return model, tokenizer


# =====================================================
# MEMUAT RESOURCE
# =====================================================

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

    cleaned, processed = preprocess_text(text)

    if not processed:
        raise ValueError("Teks tidak boleh kosong.")

    inputs = tokenizer(
        processed,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    token_count = len(
        tokenizer.encode(
            processed,
            truncation=False
        )
    )

    truncated = token_count > 512

    with torch.inference_mode():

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

    return prediction, scores, cleaned, processed, truncated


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

        cleaned_texts = [
            clean_review(str(text))
            for text in batch_texts
        ]

        processed_texts = [
            normalize_review(text)
            for text in cleaned_texts
        ]

        valid_positions = [
            i for i, text in enumerate(processed_texts)
            if text.strip()
        ]

        batch_predictions = {}

        if valid_positions:

            valid_texts = [
                processed_texts[i]
                for i in valid_positions
            ]

            inputs = tokenizer(
                valid_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )

            with torch.inference_mode():

                outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                )

            for position, probs in zip(
                valid_positions,
                probabilities
            ):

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

                batch_predictions[position] = (
                    prediction,
                    scores
                )

        for i, original in enumerate(batch_texts):

            if i not in batch_predictions:

                results.append({
                    "Teks": original,
                    "Teks Preprocessing": "",
                    "Sentimen": "Tidak dapat diproses",
                    "Confidence": 0,
                    "Positif (%)": 0,
                    "Netral (%)": 0,
                    "Negatif (%)": 0
                })

                continue

            prediction, scores = batch_predictions[i]

            results.append({
                "Teks": original,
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
# HEADER WEBSITE
# =====================================================

st.markdown("""
<div class="hero">
    <h1>Analisis Sentimen</h1>
    <p>
        Kenali sentimen positif, netral, atau negatif
        dalam teks berbahasa Indonesia menggunakan IndoBERT.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# NAVIGASI
# =====================================================

st.sidebar.markdown(
    "## 📊 Analisis Sentimen"
)

st.sidebar.caption(
    "Aplikasi Analisis Sentimen Bahasa Indonesia"
)

page = st.sidebar.radio(
    "MENU UTAMA",
    [
        "Prediksi Teks",
        "Batch Prediction",
        "Dashboard"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Model: IndoBERT Fine-Tuning"
)

st.sidebar.caption("Perangkat: CPU")


# =====================================================
# PREDIKSI TEKS
# =====================================================

if page == "Prediksi Teks":

    st.markdown(
        '<div class="section-title">Masukkan Teks</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Ketik atau tempel teks yang ingin dianalisis.</div>',
        unsafe_allow_html=True
    )

    text_input = st.text_area(
        "Teks yang ingin dianalisis",
        placeholder="Misalnya, proses pengajuannya mudah dan cepat.",
        height=150,
        max_chars=5000
    )

    st.caption(
        f"{len(text_input)} / 5.000 karakter"
    )

    st.markdown("**Coba contoh:**")

    example1, example2, example3 = st.columns(3)

    with example1:
        if st.button("😊 Positif", use_container_width=True):
            st.session_state["example_text"] = (
                "Aplikasi sangat membantu dan prosesnya cepat"
            )
            st.rerun()

    with example2:
        if st.button("😐 Netral", use_container_width=True):
            st.session_state["example_text"] = (
                "Saya ingin mengetahui informasi lebih lanjut"
            )
            st.rerun()

    with example3:
        if st.button("😠 Negatif", use_container_width=True):
            st.session_state["example_text"] = (
                "Saya kecewa karena pelayanan sangat buruk"
            )
            st.rerun()

    if "example_text" in st.session_state:
        st.info(
            "Contoh teks: " + st.session_state["example_text"]
        )

    if st.button(
        "🔍 Deteksi Sentimen",
        type="primary",
        use_container_width=True
    ):

        if not text_input.strip():

            st.warning(
                "Silakan masukkan teks terlebih dahulu."
            )

        else:

            try:

                with st.spinner("Sedang menganalisis teks..."):

                    prediction, scores, cleaned, processed, truncated = predict_text(
                        text_input
                    )

                color = LABEL_COLORS[prediction]

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Sentimen Terdeteksi</div>
                        <div class="result-value" style="color:{color}">
                            {prediction}
                        </div>
                        <div class="result-label">
                            Confidence Score: {scores[prediction]:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                st.subheader("Probabilitas Sentimen")

                for label in LABEL_ORDER:

                    score = scores[label]

                    st.write(
                        f"**{label}: {score:.2f}%**"
                    )

                    st.progress(
                        min(score / 100, 1.0)
                    )

                if truncated:
                    st.warning(
                        "Teks melebihi batas 512 token. "
                        "Prediksi hanya menggunakan bagian awal teks."
                    )

                with st.expander("Detail pemrosesan teks"):

                    st.write("**Setelah dibersihkan:**")
                    st.write(cleaned)

                    st.write("**Setelah normalisasi:**")
                    st.write(processed)

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan: {e}"
                )


# =====================================================
# BATCH PREDICTION
# =====================================================

elif page == "Batch Prediction":

    st.markdown(
        '<div class="section-title">Batch Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Unggah file CSV atau Excel untuk menganalisis banyak ulasan sekaligus.</div>',
        unsafe_allow_html=True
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
                type="primary",
                use_container_width=True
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

                    result_df[text_column] = (
                        original_df[text_column].astype(str).values
                    )

                    st.session_state["batch_results"] = result_df

                    st.session_state["batch_original"] = original_df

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
                        type="primary",
                        use_container_width=True
                    )

                    st.info(
                        "Buka menu Dashboard untuk melihat grafik dan WordCloud."
                    )

        except Exception as e:

            st.error(
                f"File gagal diproses: {e}"
            )


# =====================================================
# DASHBOARD
# =====================================================

elif page == "Dashboard":

    st.markdown(
        '<div class="section-title">Dashboard Analisis Sentimen</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-desc">Ringkasan hasil analisis ulasan menggunakan IndoBERT.</div>',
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

    df = df[
        df["Sentimen"].isin(LABEL_ORDER)
    ].copy()

    total = len(df)

    positive = (df["Sentimen"] == "Positif").sum()

    neutral = (df["Sentimen"] == "Netral").sum()

    negative = (df["Sentimen"] == "Negatif").sum()

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Total Ulasan", total),
        (c2, "Positif", positive),
        (c3, "Netral", neutral),
        (c4, "Negatif", negative)
    ]

    for col, label, value in metrics:

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value:,}</div>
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
        .reindex(LABEL_ORDER, fill_value=0)
    )

    with col1:

        st.subheader("Pie Chart")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            sentiment_counts.values,
            labels=sentiment_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=[
                LABEL_COLORS[label]
                for label in LABEL_ORDER
            ]
        )

        ax.axis("equal")

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Bar Chart")

        st.bar_chart(
            sentiment_counts,
            color="#2563EB"
        )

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
# FOOTER
# =====================================================

st.markdown("""
<hr>
<div style="
    text-align:center;
    color:#64748B;
    font-size:12px;
    padding:15px;
">
    Analisis Sentimen · IndoBERT
</div>
""", unsafe_allow_html=True)
