<div align="center">

# MCP-RAG

**Multi-domain RAG with Model Context Protocol tool routing.**

Ask a question, and the system retrieves grounded context from your PDFs *and* routes to specialised MCP servers — maths, physics, social — when the question needs a tool, not just a document.

![Python](https://img.shields.io/badge/Python-0f5c4a?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0f5c4a?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-0f5c4a?style=flat-square)
![MCP](https://img.shields.io/badge/Model_Context_Protocol-0f5c4a?style=flat-square)

</div>

## Why this exists

Most RAG demos answer from documents and stop there. Real questions are mixed: part document lookup, part calculation, part domain knowledge. MCP-RAG explores that boundary — retrieval for what your documents know, MCP tools for what they don't.

## How it works

1. **Ingest** — PDFs are loaded with PyMuPDF, split into 700-character chunks with 150-character overlap, keeping source metadata on every chunk.
2. **Embed** — chunks are embedded locally with `all-MiniLM-L6-v2` (384-dim, sentence-transformers), so document content never leaves your machine for embedding.
3. **Store** — embeddings live in a FAISS vector store for fast similarity search.
4. **Route** — a YAML-configured MCP client starts domain servers (maths, physics, social) and calls their tools when a question needs computation or domain logic.
5. **Answer** — GPT-4o (temperature 0) composes the final answer from retrieved context and tool results.
6. **Trace** — every run is traced with Langfuse, so retrieval and tool calls are observable end to end.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangChain |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector store | FAISS |
| PDF parsing | PyMuPDF |
| LLM | GPT-4o via LangChain OpenAI |
| Tool protocol | Model Context Protocol (MCP), YAML-configured multi-server client |
| Observability | Langfuse tracing |

## Repository layout

- `main.ipynb` — the full pipeline: MCP client, PDF processing, embedding manager, vector store, and question answering, with executed outputs.

## Getting started

```bash
git clone https://github.com/Yogesh07050/MCP-RAG.git
cd MCP-RAG
pip install langchain langchain-community langchain-openai langchain-text-splitters \
            sentence-transformers faiss-cpu pymupdf python-dotenv langfuse pyyaml
```

Create a `.env` file:

```env
OPENAI_API_KEY=your_key_here
LANGFUSE_PUBLIC_KEY=your_key_here
LANGFUSE_SECRET_KEY=your_key_here
```

Then open `main.ipynb` and run the cells top to bottom. You'll also need a `servers_config.yaml` pointing at your MCP domain servers.

## Roadmap

- [ ] Extract the notebook into a `src/` package with a CLI
- [ ] Add `requirements.txt` and `.env.example`
- [ ] Evaluation set: retrieval precision + tool-routing accuracy
- [ ] Swap the custom MCP client for the official MCP Python SDK

---

Built by [Yogesh Mahalingam K](https://github.com/Yogesh07050) — Junior ML Developer building grounded AI that answers from evidence, not imagination.
