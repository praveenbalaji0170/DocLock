
import streamlit as st
import fitz
import nltk
import numpy as np
from langdetect import detect
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from docx import Document

nltk.download("punkt")

st.title("AI Multilingual Document Translator")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
query = st.text_input("Enter translation request (example: translate to tamil)")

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

if uploaded_file and query:

    target_lang=None

    for lang in LANGUAGE_ROUTER:
        if lang in query.lower():
            target_lang=LANGUAGE_ROUTER[lang]

    if target_lang is None:
        st.error("Language not detected")
        st.stop()

    st.write("Target Language:",target_lang)

    with open("temp.pdf","wb") as f:
        f.write(uploaded_file.read())

    doc=fitz.open("temp.pdf")

    embed_model=SentenceTransformer("all-MiniLM-L6-v2")

    tokenizer=AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    translator=AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

    qe_scores=[]
    segment_count=0

    output_doc=Document()

    blocks=[]

    for page in doc:
        for block in page.get_text("blocks"):
            blocks.append(block[4].strip())

    for block in blocks:

        if not block:
            continue

        sentences=sent_tokenize(block)

        translated_block=""

        for sent in sentences:

            segment_count+=1

            tokenizer.src_lang="eng_Latn"

            encoded=tokenizer(sent,return_tensors="pt")

            generated=translator.generate(
                **encoded,
                forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang)
            )

            translation=tokenizer.decode(generated[0],skip_special_tokens=True)

            translated_block+=translation+" "

        output_doc.add_paragraph(translated_block)

    output_doc.save("translated_output.docx")

    st.success("Translation Completed")

    with open("translated_output.docx","rb") as file:
        st.download_button(
            label="Download Translated Document",
            data=file,
            file_name="translated_output.docx"
        )
