# 🩺 Diabetes Nutrition RAG Assistant

> A Retrieval-Augmented Generation (RAG) system that turns a clinical nutrition textbook into structured, evidence-grounded diabetes nutrition reports.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Retrieval](https://img.shields.io/badge/Retrieval-TF--IDF%20%2B%20BM25%20%2B%20Embeddings-teal) ![LLM](https://img.shields.io/badge/LLM-OpenRouter-purple)

![Project pipeline](docs/pipeline.png)

## Why this project?

A general-purpose LLM can give confident nutrition advice with no traceable source. This project makes the model work from passages retrieved from a specific reference, *Nutritional Management of Diabetes Mellitus* (Frost, 2003), and lets it decline when the retrieved evidence is weak.

## Highlights

- **Hybrid retrieval:** TF-IDF and BM25 match exact terms, while sentence embeddings (`all-MiniLM-L6-v2`) match meaning.
- **Cross-encoder reranking:** `ms-marco-MiniLM-L12-v2` re-scores the top 40 candidates and keeps the best 10.
- **Confidence gate:** no report is generated if the best rerank score is below the threshold (default 3.0).
- **Grounding rules:** the prompt instructs the model to use only the retrieved context.
- **Transparency:** the app shows the source chunks, rerank scores and answer-to-context similarity.
- **Adjustable settings:** retrieval weights, candidate count, word budget and model are set from the sidebar.

## What we built

| Stage | What it does | File |
|---|---|---|
| 1. Loading | Extracts text from the PDF with Docling | `01_documents.py` |
| 2. Preprocessing | Removes PDF artifacts, links and front matter | `02_preprocessing.py` |
| 3. Chunking | Splits text into overlapping, section-aware chunks with metadata | `03_chunking.py` |
| 4. Representation | Builds TF-IDF, BM25 and embedding indexes | `04_vector_representation.py` |
| 5. Persistence | Saves the indexes to disk (ChromaDB is not used, despite the filename) | `05_create_chroma_store.py` |
| 6. Retrieval | Orchestrates query building, retrieval, reranking and context | `06_retrieve_context.py` |
| 7. Prompting | Prompting, generation and evaluation code exported from the notebook | `07_prompting.py` |

The retrieval logic was also refactored into single-purpose modules:

| Module | Responsibility |
|---|---|
| `intent_detector.py` | Classifies the question (foods to avoid, meal plan, exercise, ...) |
| `query_builder.py` | Combines question, condition, intent and domain keywords |
| `context_builder.py` | Adaptive score filtering, near-duplicate removal, word budget |
| `prompt_builder.py` | Builds a prompt that requires source citations |
| `llm_client.py` | Calls the OpenRouter API with readable errors |
| `retrieval_report.py` | Explains what was kept, dropped and why |

## Two apps

| App | Purpose |
|---|---|
| `streamlit_app.py` | **Main app.** Self-contained: chunk CSV in, 10-section nutrition report out |
| `streamlit uii.py` | **Pipeline explorer.** Shows each step of the modular pipeline. Demo mode uses a small sample corpus and a word-overlap scorer |

The diagram above describes the main app. Intent detection and adaptive filtering belong to the modular pipeline.

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

1. Upload a chunk CSV with a `chunk_text` column, or place `semantic_chunks_final.csv` next to the app.
2. Enter your [OpenRouter API key](https://openrouter.ai/keys) in the sidebar.
3. Choose the diabetes type (Type 1, Type 2, Pre-Diabetes or Gestational) and generate the report.

To try the explorer:

```bash
streamlit run "streamlit uii.py"
```

### Building the chunk file from the PDF

The book and the generated CSV are not included. Use your own copy, set `PDF_PATH` in `01_documents.py`, then run:

```bash
pip install docling
python 02_preprocessing.py
python 03_chunking.py
```

## What we learned

- **One search method is not enough.** Keyword and semantic search cover different weaknesses, so we combined them.
- **Retrieval is not the final ranking.** A fast search gathers candidates and a slower cross-encoder orders them.
- **Data quality comes first.** Cleaning and chunking decide what the model is able to see.
- **The user's question matters.** The refactored query builder keeps it, instead of searching by condition only.
- **Refusing is a feature.** In a health context, weak evidence should not produce a confident answer.
- **Modular code is easier to debug.** Separate modules and a retrieval report show where a result came from.

## Known limitations

- `retriever.py` and `reranker.py` are not in the repository, so `06_retrieve_context.py` cannot run, and the explorer's Live mode cannot use real retrieval.
- `07_prompting.py` is notebook code that depends on variables defined elsewhere, so it does not run on its own.
- In `streamlit_app.py`, a custom question guides retrieval but is not passed to the report prompt.
- The source book dates from 2003, so some recommendations may be outdated.
- Answer-to-context similarity is only a rough signal. It does not verify that each claim is correct.
- There is no evaluation dataset yet, so retrieval and answer quality have not been measured.

## Roadmap

- [ ] Add the missing retriever and reranker modules
- [ ] Pass the user's question into the report prompt
- [ ] Add an evaluation set (Recall@k, faithfulness)
- [ ] Add newer clinical guidelines as sources
- [ ] Support page-level citations

## ⚠️ Disclaimer

This is an educational project and does not provide medical advice. Consult a physician or registered dietitian before changing your diet or medication.
