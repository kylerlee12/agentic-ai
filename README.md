# Agent RAG

A LangChain-based RAG agent that uses Ollama for local LLM inference and FAISS for document retrieval.

**Dual-LLM architecture (Executor + Reviewer):**

- **Executor (Student):** Interprets questions, uses RAG (notes + Wikipedia), and produces answers with reasoning.
- **Reviewer (Judge):** Critiques the Executor’s answer (logical consistency, correctness, hallucinations) and gives structured feedback. You can optionally run one refinement round where the Executor revises its answer using that feedback.

Use a different model for the Reviewer by setting `REVIEWER_MODEL` (e.g. `REVIEWER_MODEL=qwen3:4b ./run.sh`).

## Prerequisites

1. **Ollama** — Install and run locally: https://ollama.ai  
   - Default Executor (Student, fast): `ollama pull qwen2.5:0.5b`
   - Optional larger Executor: `ollama pull qwen2.5:1.8b` (slower, higher quality)
   - Recommended Reviewer (Judge): `ollama pull qwen3:4b`
   - Pull the embedding model: `ollama pull nomic-embed-text`

2. **Python 3.10+**

## Setup

### 1. Create and activate virtual environment

```bash
# Create venv (if you don't have one)
python3 -m venv venv

# Activate venv
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ensure RAG notes exist

The agent loads notes from `rag/notes.txt`. Add your content there (e.g., physics notes) for retrieval.

## Run

**Option A — Use the run script (no activation needed):**
```bash
./run.sh
```

**Option B — Use venv's Python directly:**
```bash
./venv/bin/python agent_rag.py
```

**Option C — Activate venv first, then run:**
```bash
source venv/bin/activate
python agent_rag.py
```

Make sure **Ollama is running** and the **qwen3-vl:2b** model is pulled before running.

**No response or empty answers?** Ensure Ollama is running and the model is pulled. Some models may return empty for certain prompts.

**Faster runs:**
- The RAG search index is saved to `rag/faiss_index/` after the first run. Later runs load it in seconds instead of re-embedding (1–3 min). Delete that folder to rebuild if you change `rag/notes.txt` or `rag/wikipedia/`.
- To skip the refinement step (2 LLM calls per turn instead of 3): `SKIP_REFINEMENT=1 ./run.sh`

---

## Material Design RAG Framework

A multi-agent RAG system for designing material microstructures to achieve target properties:

- **Student Agent** (Qwen 2B): Uses RAG, calls Gmsh for mesh generation and FEniCS for RVE analysis
- **Judge Agent** (Qwen 4B): Evaluates if computed properties match desired properties
- **successful_results/**: Saves all approved designs

```bash
# Pull models
ollama pull qwen3-vl:2b
ollama pull qwen3:4b

# Install gmsh
pip install gmsh

# Run (use venv's Python directly — no activation needed)
./run_material_rag.sh '{"E_eff": 80, "nu_eff": 0.3}'
# or: ./venv/bin/python -m material_rag.run '{"E_eff": 80, "nu_eff": 0.3}'
```

See [material_rag/README.md](material_rag/README.md) for details.
