import streamlit as st
import fitz
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from docx import Document

# ================================
# SENTENCE SEGMENTATION
# ================================
def split_sentences(text):
    sentences = re.split(r'(?<=[.!?]) +', text)
    return [s.strip() for s in sentences if s.strip()]

# ================================
# STREAMLIT UI
# ================================
st.title("🌍 AI Multilingual Document Translator")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
query = st.text_input("Enter translation request (Example: translate to tamil)")

# ================================
# LANGUAGE ROUTER
# ================================
LANGUAGE_ROUTER = {
"english":"eng_Latn",
"french":"fra_Latn",
"spanish":"spa_Latn",
"german":"deu_Latn",
"tamil":"tam_Taml",
"hindi":"hin_Deva",
"japanese":"jpn_Jpan",
"arabic":"arb_Arab",
"swahili":"swh_Latn",
"vietnamese":"vie_Latn",
"thai":"tha_Thai"
}

# ================================
# LOAD MODELS (CACHE)
# ================================
@st.cache_resource
def load_models():

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    tokenizer = AutoTokenizer.from_pretrained(
        "facebook/nllb-200-distilled-600M"
    )

    translator = AutoModelForSeq2SeqLM.from_pretrained(
        "facebook/nllb-200-distilled-600M"
    )

    return embed_model, tokenizer, translator

# ================================
# BATCH TRANSLATION FUNCTION
# ================================
def batch_translate(sentences, tokenizer, translator, target_lang):

    tokenizer.src_lang = "eng_Latn"

    encoded = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    generated = translator.generate(
        **encoded,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang)
    )

    translations = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True
    )

    return translations

# ================================
# MAIN PROCESS
# ================================
if uploaded_file and query:

    target_lang = None

    for lang in LANGUAGE_ROUTER:
        if lang in query.lower():
            target_lang = LANGUAGE_ROUTER[lang]

    if target_lang is None:
        st.error("❌ Language not detected")
        st.stop()

    st.success(f"Target Language: {target_lang}")

    embed_model, tokenizer, translator = load_models()

    with open("temp.pdf","wb") as f:
        f.write(uploaded_file.read())

    doc = fitz.open("temp.pdf")

    blocks = []

    for page in doc:
        for block in page.get_text("blocks"):
            blocks.append(block[4].strip())

    qe_scores = []
    segment_count = 0

    output_doc = Document()

    progress = st.progress(0)

    results_container = st.container()

    total_blocks = len(blocks)
    current_block = 0

    for block in blocks:

        current_block += 1
        progress.progress(current_block / total_blocks)

        if not block:
            continue

        sentences = split_sentences(block)

        # ================================
        # BATCH TRANSLATION
        # ================================
        translations = batch_translate(
            sentences,
            tokenizer,
            translator,
            target_lang
        )

        # ================================
        # BATCH EMBEDDINGS
        # ================================
        source_embeddings = embed_model.encode(sentences)
        translated_embeddings = embed_model.encode(translations)

        translated_block = ""

        for sent, translation, emb1, emb2 in zip(
            sentences,
            translations,
            source_embeddings,
            translated_embeddings
        ):

            segment_count += 1

            qe = cosine_similarity([emb1],[emb2])[0][0]
            qe_scores.append(qe)

            translated_block += translation + " "

            with results_container:
                st.write("Segment:", segment_count)
                st.write("Source:", sent)
                st.write("Translation:", translation)
                st.write("QE Score:", round(qe,3))
                st.write("---")

        output_doc.add_paragraph(translated_block)

    output_doc.save("translated_output.docx")

    st.success("✅ Translation Completed")

    with open("translated_output.docx","rb") as file:

        st.download_button(
            label="📥 Download Translated Document",
            data=file,
            file_name="translated_output.docx"
        )

    st.subheader("📊 Translation Summary")

    st.write("Total Segments:", segment_count)

    if qe_scores:
        st.write("Average QE Score:", round(np.mean(qe_scores),3))
