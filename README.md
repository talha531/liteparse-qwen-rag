# Postnatal Care RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions about the **WHO Postnatal Care Guidelines (2013)**, grounded entirely in the source document. Every answer is generated from retrieved passages of the actual guideline — not from the model's general knowledge — and runs fully locally with open-source tools.

## How it works

1. **Parse** — The WHO Postnatal Care Guidelines PDF is parsed into structured markdown using LiteParse.
2. **Chunk** — The parsed text is split into overlapping chunks (1,200 characters, 200-character overlap) to preserve context across boundaries.
3. **Embed** — Each chunk is converted into a vector using the `bge-small-en` sentence embedding model.
4. **Index** — All chunk vectors are stored in a FAISS index for fast similarity search.
5. **Retrieve** — For a given question, the top-k most relevant chunks are retrieved from the index.
6. **Generate** — The question and retrieved chunks are passed to a local `Qwen2.5-1.5B-Instruct` model, which generates an answer grounded strictly in that context.

```
PDF → parse → chunk → embed → FAISS index
                                    │
User question ──────────────► retrieve top-k chunks
                                    │
                          prompt + context → local LLM → answer
```

## Tech stack

| Component | Tool |
|---|---|
| PDF parsing | [LiteParse](https://pypi.org/project/liteparse/) |
| Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`) |
| Vector search | `faiss-cpu` |
| Language model | `Qwen/Qwen2.5-1.5B-Instruct` via `transformers` |
| Inference | `accelerate` |

## Getting started

### Prerequisites

- Python 3.9+
- A GPU is recommended but not required (the notebook uses `device_map="auto"`)

### Installation

```bash
pip install liteparse
pip install sentence-transformers faiss-cpu transformers accelerate
```

### Usage

1. Place the source PDF (`Postnatal_Care_Guidelines_web_v2.pdf`) in your working directory.
2. Open and run `Postnatal.ipynb` top to bottom. This will:
   - Parse the PDF into markdown and save it as `parsed_document.md`
   - Chunk the text and build sentence embeddings
   - Create a FAISS index from the embeddings
   - Load the local `Qwen2.5-1.5B-Instruct` model
3. Ask a question through the `rag_query()` function, or use the interactive chat loop at the end of the notebook:

```python
question = "How many postnatal contacts are recommended?"
answer, sources = rag_query(question)
print(answer)
```

Or run the built-in CLI chatbot:

```
======================================================================
LOCAL LITEPARSE RAG CHATBOT
Type 'exit' to stop
======================================================================

You: How many postnatal contacts are recommended?

Assistant:
The guideline recommends at least four postnatal contacts: within the
first 24 hours after birth, on day 3, between days 7 and 14, and at
6 weeks after birth.

Sources:
- Chunk 12 (score=0.842)
```

## Example

**Question:** How many postnatal contacts are recommended?

**Answer:** The guideline recommends at least four postnatal contacts — within the first 24 hours after birth, on day 3, between days 7 and 14, and at 6 weeks after birth.

*Source: WHO Postnatal Care Guidelines, retrieved chunk 12*

## Project stats

- **157,925** characters parsed from the source PDF
- **1,200 / 200** chunk size / overlap (characters)
- **4** chunks retrieved per query (top-k)
- **1.5B** parameters in the local language model

## Notes

- If the answer isn't present in the retrieved context, the assistant responds with *"I could not find this information in the document"* instead of guessing.
- The entire pipeline runs offline after the initial model downloads — no external API calls are made at inference time.
- This approach can be adapted to other guideline documents or healthcare knowledge bases by swapping the source PDF.

## License and attribution

The source document, *WHO recommendations on postnatal care of the mother and newborn* (2013), is © World Health Organization. See the WHO website for reuse terms. This repository contains only the RAG pipeline code, not a redistribution of the guideline content.

## Author

**Talha** — talhatariq0050@gmail.com
