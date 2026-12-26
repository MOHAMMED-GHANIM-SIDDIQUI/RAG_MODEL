<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/rag-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/rag-light.svg" width="100%" alt="Constitution Chatbot. Question answering on the Constitution of India, with sources."></picture>

# Constitution Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions about the Constitution of India from a PDF copy and shows the passages used for each answer. It is built with LangChain, Hugging Face embeddings, FAISS, a Groq-hosted LLM and Streamlit. Answers can also be converted to audio.

## How it works

```mermaid
flowchart LR
    A["CONSTITUTION.pdf"] --> B["PyPDFLoader"]
    B --> C["Text splitter"]
    C --> D["Hugging Face embeddings"]
    D --> E["FAISS index"]
    F["User question"] --> G["Retriever"]
    E --> G
    G --> H["Prompt with retrieved context"]
    H --> I["Groq chat model"]
    I --> J["Answer + source snippets"]
    J --> K["Streamlit UI"]
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python build_index.py            # creates the FAISS index
```

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key"
FAISS_INDEX_TRUSTED = "true"
ENABLE_AUDIO = "true"
```

Then run `streamlit run main.py`.

| Setting | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | API key for the Groq chat model |
| `FAISS_INDEX_TRUSTED` | Yes | Confirms that the local index was built by you |
| `RAG_GROQ_MODEL` | No | Changes the default Groq model |
| `ENABLE_AUDIO` | No | Turns audio output on or off |

FAISS stores its index with pickle, which can run code when loaded. For this reason the app only loads the index when `FAISS_INDEX_TRUSTED=true`, and this should only be set for an index you created yourself.

## Project structure

```text
constitution-rag-chatbot/
|-- main.py
|-- build_index.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- data/
|   `-- CONSTITUTION.pdf
|-- notebooks/
|   `-- RAG_CONSTITUTION.ipynb
|-- src/
|   `-- constitution_rag/
|       |-- app.py
|       |-- audio.py
|       |-- indexing.py
|       |-- rag_chain.py
|       `-- settings.py
`-- tests/
    `-- test_settings.py
```

To run the tests, set `PYTHONPATH=src` and run `pytest -q`.

## Limitations

- Answers are based only on the retrieved passages and may be incomplete. This is not legal advice.
- Page numbers are not shown with the citations yet.
- Retrieval quality has not been measured with an evaluation set.
