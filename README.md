
# AI Multilingual Document Localization System

This project is an AI-powered document translation system that automatically translates PDF documents into multiple languages using a multilingual machine translation model.

## Features

- Upload PDF documents
- Query-based language selection
- Automatic multilingual translation
- Support for multiple languages using NLLB
- DOCX output generation
- Streamlit web interface

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- HuggingFace Transformers
- Sentence Transformers
- FAISS
- NLTK
- LangDetect
- Scikit-learn
- python-docx

## Translation Model

This project uses the **NLLB (No Language Left Behind)** multilingual translation model developed by Meta, which supports around 200 languages.

## How to Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Project Structure

```
streamlit_document_localization_app/
├── app.py
├── requirements.txt
└── README.md
```
