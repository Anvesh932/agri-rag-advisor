# Graph Report - agri-rag-advisor  (2026-12-08)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 524 nodes · 774 edges · 40 communities (26 shown, 14 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 28 edges (avg confidence: 0.94)
- Token cost: 2,254 input · 361 output

## Graph Freshness
- Built from commit: `05691560`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Text Preprocessing
- Ethical Guardrails
- LLM Pipeline
- Multilingual Translation
- Project Dependencies
- Central Configuration
- LLM Generation
- Speech Transcription
- Backend Guardrails
- Ollama Server
- Docker Compose
- AGRIS Data Fetch
- Domain Glossary
- Interview Prep
- Code Walkthrough
- OpenSpec Awareness
- Repository Layout
- Design Documentation
- Voice Input Specs
- Voice Input Specs
- OpsX Exploration
- Proposal
- Task List
- Agent Instructions
- Evaluation Results
- Quality Backlog
- Sources

## God Nodes (most connected - your core abstractions)
1. `tokenize()` - 18 edges
2. `Interview Prep — Agri-RAG Advisor, Explained Simply` - 16 edges
3. `PART A — BACKEND` - 16 edges
4. `generate()` - 14 edges
5. `apply_glossary()` - 13 edges
6. `query()` - 12 edges
7. `ensure_ollama()` - 12 edges
8. `chunk_text()` - 11 edges
9. `clean_text()` - 10 edges
10. `check_output()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `A13. `backend/preprocess.py` + `backend/fetch_agris.py` — the data pipeline` --references--> `chunk_text()`  [INFERRED]
  docs/code-walkthrough.md → backend/app/preprocess.py
- `2.8 BM25 (the other retriever)` --references--> `tokenize()`  [INFERRED]
  docs/detailedexplanation.md → backend/app/preprocess.py
- `2.5 Preprocessing and chunking` --references--> `test_preprocess_corpus_performance_gate()`  [INFERRED]
  docs/detailedexplanation.md → backend/tests/test_preprocess.py
- `3.1 Serving: Ollama and quantization` --references--> `generate()`  [INFERRED]
  docs/detailedexplanation.md → backend/app/llm.py
- `A1. `backend/app/config.py` — one source of truth` --references--> `Settings`  [INFERRED]
  docs/code-walkthrough.md → backend/app/config.py

## Import Cycles
- None detected.

## Communities (40 total, 14 thin omitted)

### Community 0 - "Text Preprocessing"
Cohesion: 0.09
Nodes (27): chunk_text(), clean_text(), _nlp(), preprocess_document(), tokenize(), tokenize_batch(), _tokens_from_doc(), main() (+19 more)

### Community 1 - "Ethical Guardrails"
Cohesion: 0.09
Nodes (19): apply_guardrails(), check_output(), niche_filter(), temporal_filter(), _cache_get(), _cache_key(), _cache_set(), health() (+11 more)

### Community 2 - "LLM Pipeline"
Cohesion: 0.05
Nodes (36): 1.1 What goes wrong with a plain LLM, 1.2 Three ways to inject knowledge into an LLM, 1.3 The pipeline in one line, 2.1 Where the documents come from (AGRIS + AGROVOC), 2.2 The XML format (Dublin Core), 2.3 Streaming parse (why not load the file?), 2.4 The filter (81k → 19.5k), 2.5 Preprocessing and chunking (+28 more)

### Community 3 - "Multilingual Translation"
Cohesion: 0.08
Nodes (9): get_translator(), to_mbart(), translate(), stubbed_rag(), test_faiss_index_uses_inner_product(), test_search_returns_relevant_top_results(), test_translate_bengali_to_english_rice_question(), test_translate_hindi_to_english() (+1 more)

### Community 4 - "Project Dependencies"
Cohesion: 0.09
Nodes (26): dependencies, react@^18.3.1, react-dom@^18.3.1, devDependencies, vite@^5.4.0, @vitejs/plugin-react@^4.3.1, name, private (+18 more)

### Community 5 - "Central Configuration"
Cohesion: 0.10
Nodes (9): Settings, Config, encode(), encode_query(), get_encoder(), main(), test_absolute_paths_are_kept(), test_relative_data_paths_resolve_against_project_root() (+1 more)

### Community 6 - "LLM Generation"
Cohesion: 0.11
Nodes (15): generate(), generate_local(), generate_ollama(), generate_remote(), ollama_model_name(), resolve_model(), _patch_post(), test_generate_accepts_explicit_ollama_provider() (+7 more)

### Community 7 - "Speech Transcription"
Cohesion: 0.10
Nodes (8): get_pipeline(), transcribe(), validate_upload(), _wav_duration(), test_transcribe_oversize_audio_rejected(), test_transcribe_real_english_voice_sample(), test_transcribe_success_returns_text_language_duration(), _wav_bytes()

### Community 8 - "Backend Guardrails"
Cohesion: 0.11
Nodes (16): Retriever, A10. `backend/app/transcribe.py` — voice in, A12. `backend/app/main.py` — the API surface, A13. `backend/preprocess.py` + `backend/fetch_agris.py` — the data pipeline, A14. Backend tests — what each file locks down, A15. `evaluation/run_eval.py` — the eval harness + MLflow experiment tracking, A3. `backend/app/embeddings.py` — text → 384 floats, A4. `backend/build_faiss_index.py` — offline indexing (+8 more)

### Community 9 - "Ollama Server"
Cohesion: 0.12
Nodes (9): ensure_ollama(), find_ollama_exe(), _spawn_ollama(), test_ensure_finds_executable(), test_ensure_gives_up_after_timeout(), test_ensure_returns_true_when_server_already_running(), test_ensure_spawns_server_when_down(), fake_get() (+1 more)

### Community 10 - "Docker Compose"
Cohesion: 0.08
Nodes (23): build, depends_on, env_file, environment, extra_hosts, ports, volumes, context (+15 more)

### Community 11 - "AGRIS Data Fetch"
Cohesion: 0.16
Nodes (8): download_with_cache(), fetch_catalog(), main(), select_south_asia(), stream_records(), ask(), load_metrics(), main()

### Community 12 - "Domain Glossary"
Cohesion: 0.19
Nodes (11): apply_glossary(), _compiled(), glossary_languages(), test_glossary_applies_bengali_terms(), test_glossary_applies_hindi_terms(), test_glossary_applies_tamil_terms(), test_glossary_case_insensitive_uppercase_terms(), test_glossary_handles_inflected_forms() (+3 more)

### Community 13 - "Interview Prep"
Cohesion: 0.12
Nodes (16): 10. Guardrails (ethics layer), 11. Bugs we actually found and fixed (great interview stories), 12. How we worked (process — interviewers love this), 13. Architecture in one picture, 14. Metrics — read this before any interview, 15. Likely interview questions & crisp answers, 1. The one-sentence pitch, 2. The problem (+8 more)

### Community 14 - "Code Walkthrough"
Cohesion: 0.17
Nodes (11): B1. `frontend/src/api.js` — the transport layer, B2. `frontend/src/App.jsx` — one screen, one state machine, B3. `frontend/src/main.jsx` + `index.html` — 12 lines of boilerplate, B4. `frontend/vite.config.js` + `nginx.conf` — the dev/prod proxy pair, B5. `frontend/Dockerfile` — two-stage build, C1. `docker-compose.yml`, C2. `start.ps1` / `start-backend.ps1` / `start-frontend.ps1`, Code Walkthrough — Agri-RAG Advisor (+3 more)

### Community 15 - "OpenSpec Awareness"
Cohesion: 0.17
Nodes (11): Check for context, Ending Discovery, Guardrails, Handling Different Entry Points, OpenSpec Awareness, Planning a Change, The Stance, What You Don't Have To Do (+3 more)

### Community 16 - "Repository Layout"
Cohesion: 0.17
Nodes (11): Actually measured in this repo (local Ollama models), Agri-RAG Advisor, Architecture, Backend, Docker, Environment variables, Evaluation, Frontend (+3 more)

### Community 17 - "Design Documentation"
Cohesion: 0.18
Nodes (10): Context, Decisions, Design, Endpoint: POST /transcribe (multipart file upload), Frontend: MediaRecorder → transcript into input box, Goals / Non-Goals, Library: faster-whisper (CTranslate2) over openai-whisper, Migration Plan (+2 more)

### Community 18 - "Voice Input Specs"
Cohesion: 0.18
Nodes (10): ADDED Requirements, Purpose, Requirement: Record voice in the chat UI, Requirement: Transcribe uploaded audio to text, Scenario: English question recorded via microphone, Scenario: Farmer records and reviews before asking, Scenario: Non-English speech is auto-detected, Scenario: Recording feedback and failure (+2 more)

### Community 19 - "Voice Input Specs"
Cohesion: 0.18
Nodes (10): Purpose, Requirement: Record voice in the chat UI, Requirement: Transcribe uploaded audio to text, Requirements, Scenario: English question recorded via microphone, Scenario: Farmer records and reviews before asking, Scenario: Non-English speech is auto-detected, Scenario: Recording feedback and failure (+2 more)

### Community 20 - "OpsX Exploration"
Cohesion: 0.18
Nodes (10): Check for context, Ending Discovery, Guardrails, OpenSpec Awareness, Planning a Change, The Stance, What You Don't Have To Do, What You Might Do (+2 more)

### Community 21 - "Proposal"
Cohesion: 0.29
Nodes (6): Capabilities, Modified Capabilities, New Capabilities, Proposal, What Changes, Why

### Community 22 - "Task List"
Cohesion: 0.29
Nodes (6): 1. Backend: transcription endpoint, 2. Frontend: record-to-question-box, 3. Multilingual quality pass, 4. Evaluation harness run, 5. Docker, Tasks

### Community 23 - "Agent Instructions"
Cohesion: 0.50
Nodes (3): Project facts, Project Instructions — Agri-RAG Advisor, Standing instructions (apply to this project and future ones)

### Community 24 - "Evaluation Results"
Cohesion: 0.50
Nodes (3): Local Evaluation Results (2026-11-21), Reading these numbers, Suggested next evaluation steps

### Community 25 - "Quality Backlog"
Cohesion: 0.50
Nodes (3): Fixed, Multilingual Quality Backlog, Open items (priority order)

## Knowledge Gaps
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PART A — BACKEND` connect `Backend Guardrails` to `Text Preprocessing`, `Central Configuration`, `LLM Generation`, `Ollama Server`, `Code Walkthrough`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `tokenize()` (e.g. with `A2. `backend/app/preprocess.py` — text → tokens → chunks` and `2.8 BM25 (the other retriever)`) actually correct?**
  _`tokenize()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `Text Preprocessing` be split into smaller, more focused modules?**
  _Cohesion score 0.08888888888888889 - nodes in this community are weakly interconnected._
- **Why does `generate()` connect `LLM Generation` to `Ethical Guardrails`, `LLM Pipeline`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `generate()` (e.g. with `A7. `backend/app/translate.py` — NLLB wrapper` and `3.1 Serving: Ollama and quantization`) actually correct?**
  _`generate()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `Ethical Guardrails` be split into smaller, more focused modules?**
  _Cohesion score 0.09009009009009009 - nodes in this community are weakly interconnected._
- **Why does `tokenize()` connect `Text Preprocessing` to `Backend Guardrails`, `LLM Pipeline`, `Central Configuration`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._