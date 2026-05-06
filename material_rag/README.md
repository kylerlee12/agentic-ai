# Material Design RAG Framework

RAG-based framework to generate material microstructures that achieve desired macroscopic properties. Uses a **Student Agent** (Qwen 2B) to drive Gmsh mesh generation and FEniCS RVE analysis, and a **Judge Agent** (Qwen 4B) to evaluate results. Successful designs are saved to `successful_results/`.

## Architecture

```
User: desired properties (E_eff, nu_eff, ...)
         ↓
┌─────────────────────────────────────────────────────────┐
│  ORCHESTRATOR                                            │
│  Loop: Student → Judge → save if approved                │
└─────────────────────────────────────────────────────────┘
         ↓                           ↑
┌─────────────────────┐    ┌─────────────────────┐
│  STUDENT AGENT      │    │  JUDGE AGENT        │
│  (qwen3-vl:2b)      │    │  (qwen3:4b)         │
│  • RAG retrieval    │    │  • Compare desired  │
│  • GenerateMesh     │───→│    vs computed      │
│  • RunRVE           │    │  • Approve/reject   │
└─────────────────────┘    └─────────────────────┘
         ↓
┌─────────────────────┐
│  TOOLS              │
│  • Gmsh (mesh)      │
│  • FEniCS (RVE)     │
└─────────────────────┘
```

## Prerequisites

1. **Ollama** with models:
   - `ollama pull qwen3-vl:2b` (Student)
   - `ollama pull qwen3:4b` (Judge)
   - `ollama pull nomic-embed-text` (RAG embeddings)

2. **Gmsh** for mesh generation: `pip install gmsh`

3. **FEniCS** (optional): For full RVE homogenization. If not installed, analytical approximation is used. Add `material_rag/scripts/rve_fenics.py` for custom FEniCS/DOLFINx analysis.

## Usage

From project root (`agentic_ai/`):

```bash
# Activate venv, then:
python -m material_rag.run
```

With custom target properties:
```bash
python -m material_rag.run '{"E_eff": 80, "nu_eff": 0.3}'
```

## Output

- **successful_results/** — All approved designs saved as `result_YYYYMMDD_HHMMSS.json`
- **material_rag/workspace/** — Temporary mesh files from Gmsh

## RAG Knowledge Base

- `rag/knowledge/material_properties.txt` — Target properties (E, nu, G, K)
- `rag/knowledge/gmsh_params.txt` — Mesh parameters (cell_size, inclusion_radius, mesh_size)
- `rag/knowledge/rve_theory.txt` — Homogenization theory
