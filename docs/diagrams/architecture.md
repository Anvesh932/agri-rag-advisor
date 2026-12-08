# Agri-RAG Advisor — architecture

> Visual diagrams: [`docs/diagrams/architecture.html`](architecture.html) —
> system architecture, the hybrid-fusion retrieval algorithm, and the
> `/query` request lifecycle. Mermaid source in
> [`architecture.mmd`](architecture.mmd). The whole-repo concept map is
> [`../../graphify-out/graph.html`](../../graphify-out/graph.html).

Runtime request path, offline index build, and data stores for the hybrid
RAG agricultural advisor. Boundary: one user's laptop (Ollama local, free);
no paid services on the default path.

```mermaid
flowchart LR
    subgraph Client
        UI[React UI App.jsx]
        MIC[MediaRecorder voice]
    end

    subgraph Edge
        NG[nginx or Vite proxy]
    end

    subgraph Backend
        API[FastAPI main.py]
        TR[NLLB-200 translate]
        RT[Hybrid Retriever]
        GR[Guardrails]
        GLO[Glossary]
        LLM[LLM router]
    end

    subgraph Models
        OL[Ollama llama3.2-3b]
        WH[faster-whisper small]
    end

    subgraph Data
        FI[(faiss.index)]
        BM[(bm25.pkl)]
        ME[(meta.jsonl)]
        RD[(Redis cache)]
    end

    subgraph Offline
        FETCH[fetch_agris.py] --> PRE[preprocess.py] --> BUILD[build_faiss_index.py]
    end

    UI --> NG
    MIC --> NG
    NG --> API
    API --> TR --> RT
    RT --> FI
    RT --> BM
    FI -.row i = line i.-> ME
    RT --> GR --> LLM
    LLM --> OL
    LLM -.cache hit.-> RD
    LLM --> GLO
    API --> WH
    BUILD --> FI
    BUILD --> BM
    BUILD --> ME
```

**Component legend**

- **nginx / Vite proxy** — static frontend plus `/api/*` forwarding; `api:8000` (compose DNS) in prod, `localhost:8000` in dev.
- **NLLB-200-distilled-600M** — one model serves both directions (question→English, answer→farmer language); `forced_bos_token_id` pins the target language.
- **Hybrid Retriever** — over-fetches 25 candidates per leg, min-max normalizes each score list to [0,1], fuses 0.7 dense + 0.3 sparse; chunks found by both legs get both contributions.
- **Guardrails** — temporal (last 5 years), region/niche mismatch flags, output bias scan; flag-and-pass-through, never silent drops.
- **Glossary** — 22 agri-term regexes × hi/bn/ta, longest-phrase-first; fixes NLLB code-mixing deterministically after back-translation.
- **LLM router** — maps registry keys to Ollama names, falls back to `llama3.2:3b`; grounding SYSTEM_PROMPT restricts answers to the evidence block.
- **Ollama** — free local inference; auto-started by the API lifespan (`ensure_ollama`).
- **faster-whisper small (cpu int8)** — voice→text; transcript lands in the text box for review, never auto-submits.
- **Redis** — 24 h answer cache keyed on sha256(question+lang+model+region); a pure optimization, all Redis errors swallowed.
- **Offline pipeline** — AGRIS ODS fetch (19,562 records) → SpaCy chunking (22,874 chunks) → MiniLM embeddings + IndexFlatIP; runs once, the online path never touches it.

**Notes**

- **Trust boundary:** browser is untrusted; every input re-validated server-side (pydantic body, upload size/type/duration checks).
- **Single points of failure:** Ollama (all generation) and the index files (all retrieval). The API degrades softly — `/health` reports `index_ready` / `ollama_ready` instead of crashing.
- **Sync vs async:** every edge on the request path is synchronous; dot-dashed edges (cache hit, index↔meta) are data-consistency relationships, not calls. Multilingual answers cost 30–160 s because generation is local-CPU/GPU.
- **Positional contract:** FAISS row `i` ↔ `meta.jsonl` line `i` — the offline build must write both in one pass or metadata silently misaligns.
- **Scale path:** exact IP search is fine at 23K vectors; the LLM is the real bottleneck — scale by adding worker replicas, then switch to ANN (HNSW) only when the corpus passes ~1M.
