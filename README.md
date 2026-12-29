# epistemic-research-engine (`v1.0.0`)

[![CI](https://github.com/zaybeeeeeee/epistemic-research-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/zaybeeeeeee/epistemic-research-engine/actions/workflows/ci.yml)

A deterministic **Rust + Python (`PyO3` / `maturin`)** verification engine for auditing research claims strictly against local source documents (`.md`, `.txt`, `.pdf`).

Instead of trusting prompt instructions alone to prevent sycophancy, fact/value conflation, misquoted PDF passages, or low-trust SEO contamination, `epistemic-research-engine` wraps a model-agnostic LLM audit interface (`AuditClient`) inside compiled Rust pre-retrieval and post-generation verification gates.

---

## Architecture (8-Stage Pipeline)

```mermaid
flowchart TD
    S1["Stage 1 (Python): Boundary-Safe File Ingestion (.md / .txt / .pdf)"]
    S2["Stage 2 (Rust): Primary-Source Gate (Blocks secondary_seo & untrusted tiers)"]
    S3["Stage 3 (Rust): Field-Weighted BM25 v3 (Stateless or Stateful EpistemicIndex)"]
    S4["Stage 4 (Python AuditClient): Structured Multi-Witness Audit (EpistemicAuditV3)"]
    S5["Stage 5 (Rust): PDF-Resilient Stage A Verbatim Quote Trace & Structural Checks"]
    S6["Stage 6 (Python AuditClient): Stage B Blind Entailment Judge (0-Witness Auto-Skip)"]
    S7["Stage 7 (Rust): Damped Bayesian Multi-Witness Scorer (Chunk-Stance Dedup)"]
    S8["Stage 8 (Rust): Deterministic Policy Ceiling v3 & Calibration Invariants"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
```

| Stage | Runtime | Module | Responsibility |
| :--- | :--- | :--- | :--- |
| **1. Ingestion** | Python | `loader.py` | Boundary-safe `.md` / `.txt` / `.pdf` (`pypdf`) chunker attaching `chunk_id`, `source_tier`, and `parent_context`. |
| **2. Primary-Source Gate** | Rust | `bm25.rs` | Deterministically filters out `secondary_seo` and untrusted tiers before ranking so low-trust blogs never enter context. |
| **3. Field-Weighted BM25 v3** | Rust | `bm25.rs` / `py_bridge.rs` | `1.0x` body + `0.30x` parent context, stopword filtering, suffix normalization, and `1.5x` phrase bigrams (stateless JSON FFI or persistent `#[pyclass] EpistemicIndex`). |
| **4. Main Audit** | Python (`AuditClient`) | `providers.py` / `schemas.py` | Structured Pydantic v2 output (`EpistemicAuditV3`) separating `empirical_claims` (multi-witness `evidence_witnesses`) from `normative_or_ideological_premises`, `mixed_framing_flags`, and `logical_fallacies_detected`. |
| **5. Stage A Verbatim Trace** | Rust | `stage_a.rs` | Canonicalizes PDF layout noise (`"paleo-\ngraphic"` -> `"paleographic"`, ligatures, curly quotes, en/em dashes, whitespace) while rejecting 100% of 1-character word/digit alterations and structural witness violations (`STRAY_WITNESS_ON_UNSUPPORTED`, `MISSING_WITNESS_QUOTES`). |
| **6. Stage B Blind Entailment** | Python (`AuditClient`) | `pipeline.py` / `prompts.py` | Evaluates `CLAIM` vs. `EXACT_QUOTE` using `ENCLOSING_CHUNK` strictly for pronoun/definite-noun coreference; auto-skips the LLM call when zero Stage-A-verified witnesses exist. |
| **7. Damped Bayesian Scorer** | Rust | `bayesian.rs` | Log-odds weighting by source tier (`primary_manuscript` / `primary_text` `0.90`, `peer_reviewed` `0.80`, `historical_secondary` `0.65`, `secondary_seo` `0.00`), damping `0.50`, chunk-stance deduplication, and `conflict_index >= 0.40` escalation. |
| **8. Policy Ceiling v3** | Rust | `policy.rs` | Deterministically overrides LLM confidence and human-review flags on Stage A/B failure, Bayesian conflict or single-source caps, unsupported gaps, or calibration invariant violations (`high` forbidden when `requires_human_review=True`). |

---

## Retrieval Trade-Offs & Known Limitations (`v1.0.0` vs. `v2` Roadmap)

`v1.0.0` uses deterministic lexical **Field-Weighted BM25 v3** rather than neural vector embeddings:

* **What BM25 v3 provides in `v1.0.0`:**
  * Runs 100% locally with **zero embedding API calls** and **zero external vector database** services.
  * Produces transparent, exact scores verified to `±0.001` across Python and Rust (`make verify` runs completely offline).
* **Honest limitation:**
  * Because retrieval is purely lexical (normalized words + 2-word bigrams + parent context), it **will miss relevant passages phrased with completely different vocabulary** when zero terms overlap.
* **Out of scope for `v1.0.0` (planned `v2` roadmap):**
  * Hybrid lexical + dense semantic reranking to close synonym/paraphrase gaps.
  * Multi-provider live model evaluation sweeps against the `AuditClient` protocol.
  * Interactive audit trace UI.

---

## Verified Evaluation & Parity Progression

| Phase | Suite | Verified Result | How to Verify |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Colab Eval)** | 16-prompt adversarial benchmark across 4 failure categories | `v1` `56.2% (9/16)` -> `v2` **`93.8% (15/16)`**; 100% verbatim quote grounding, 0% outside-memory leakage, 0 regressions | Prototype baseline locked into `prompts.py` & `schemas.py` |
| **Phase 2 (`v3.1` Multi-Witness)** | 7 deterministic/PDF stress checks + 3 Stage B coreference/overclaim traps + 4 E2E branches | **`12/12 PASS`** (SEO blocking, Fact/Value separation, Mark 16 conflict, corroborated control, missing-evidence Stage B auto-skip) | Replayed deterministically in `tests/test_stress_and_pdf.py` & `tests/test_offline_e2e_replay.py` |
| **Phase 3 (`v1.0.0` Rust + Python)** | Frozen parity contract (`rust_golden_vectors_v3.json`) + full offline suite | **`24/24` golden vectors PASS** (`cargo test`, **0 compiler warnings**) + **`45/45` pytest PASS** (0 API calls) | Run `make verify` locally |

The 24 golden vectors cover Tokenizer v2 (`3`), Primary-Source Gate + Field-Weighted BM25 v3 (`2`), Stage A including messy-PDF canonical matching and 1-digit alteration rejection (`6`), Damped Bayesian scoring (`7`), and Policy Ceiling v3 (`6`).

---

## Reproducible 3-Tier 500-Chunk Benchmark

Measured locally with `python benchmarks/bench_bm25.py` (**25-run median**, `Darwin arm64`, Python `3.12.16`, 500 chunks: 400 trusted + 100 `secondary_seo` blocked by the Primary-Source Gate, `top_k=5`, strict 3-way output equality verified before timing):

| Tier | Implementation | Median Latency | Speedup vs. Python | Speedup vs. Stateless Rust |
| :--- | :--- | ---: | ---: | ---: |
| **Tier 1** | Pure Python reference (`py_retrieve_bm25_v3`) | `6.168 ms` | `1.0x` | — |
| **Tier 2** | Stateless Rust PyO3 (`retrieve_bm25_v3`, JSON `dumps`/`loads` per query) | `3.837 ms` | `1.6x` | `1.0x` |
| **Tier 3** | Stateful Rust `EpistemicIndex.query(...)` *(full `(top_5, rejected_100)` parity)* | **`0.034 ms`** | **`181.9x`** | **`113.1x`** |
| **Tier 3** | Stateful Rust `EpistemicIndex.query_top_k(...)` *(top-5 ranked chunks only)* | **`0.007 ms`** | **`822.5x`** | **`511.7x`** |
| *Index build* | One-time `EpistemicIndex(500 chunks)` construction | `4.234 ms` | *Breaks even on query 1 vs. Python, query 2 vs. Stateless* | — |

**Takeaway:** Moving BM25 to stateless Rust yielded only a `1.6x` speedup because serializing 500 chunks across JSON FFI and re-tokenizing them on every query dominated runtime. Holding pre-gated chunks and precomputed inverted IDF postings in Rust memory via `#[pyclass(frozen)] EpistemicIndex` cuts per-query latency to `0.034 ms` (`181.9x` vs. Python) with 100% identical outputs.

---

## Quickstart

### Prerequisites
* Rust toolchain (`rustc` + `cargo` via [rustup](https://rustup.rs))
* Python `3.10+` (`3.12` tested in CI)

### 1. Install & Verify Offline (`$0` — Zero API Keys Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip "maturin>=1.0,<2.0" "pytest>=8.0" "pydantic>=2.0" "pypdf>=4.0" "google-genai>=1.0"

# Compile the native Rust extension (epistemic_engine._core) and install editable package
maturin develop --release

# Run standalone Rust parity tests + full 0-API Python suite
make verify

# Reproduce the 3-tier 500-chunk latency benchmark locally
python benchmarks/bench_bm25.py
```

### 2. Optional Manual Live Audit (Local `.env` Key)

Live model calls are strictly opt-in and never executed by `make verify` or CI. To run a manual local audit against your own documents using a Google AI Studio Free Tier key:

```bash
cp .env.example .env
# Edit .env locally and set GEMINI_API_KEY=... (.env is gitignored)

epistemic-audit \
  --query "What are the paleographic and radiocarbon date ranges for 1QIsaa?" \
  --source path/to/paper.pdf:QUMRAN:peer_reviewed:"Dead Sea Scrolls 1QIsaa dating"
```

Pass `--json` for full structured output, `--top-k N` to adjust retrieved chunk count, or `--model <id>` to override the default model.

### 3. Python API Example (Stateful Index + Custom `AuditClient`)

```python
from epistemic_engine import (
    EpistemicIndex,
    ReplayAuditClient,
    load_research_file,
    run_epistemic_pipeline,
)

chunks = load_research_file(
    "paper.pdf",
    doc_id="PAPER1",
    source_tier="peer_reviewed",
    parent_context="Qumran 1QIsaa paleographic and radiocarbon dating",
)

# Build the stateful Rust BM25 v3 index once; query repeatedly with zero corpus JSON overhead
index = EpistemicIndex(chunks)
top_chunks, blocked_chunks = index.query("1QIsaa paleographic dating", top_k=4)
```

---

## Repository Layout

```text
epistemic-research-engine/
├── .github/workflows/ci.yml        # GitHub Actions CI: RUSTFLAGS="-D warnings" cargo test + maturin + pytest
├── .gitignore                      # Excludes .env, target/, .venv/, *.so, *.pyd, checkpoints, __pycache__/
├── .env.example                    # Placeholder GEMINI_API_KEY template
├── Makefile                        # Single-command `make verify` (cargo test + pytest)
├── pyproject.toml                  # Unified mixed Rust/Python maturin build config
├── README.md
├── epistemic_core/                 # Standalone Rust crate + optional PyO3 bridge
│   ├── Cargo.toml
│   ├── src/
│   │   ├── lib.rs
│   │   ├── schema.rs
│   │   ├── tokenizer.rs
│   │   ├── bm25.rs                 # Primary-Source Gate + stateless BM25 v3 + stateful Bm25Index
│   │   ├── stage_a.rs              # PDF-resilient canonical text normalization & verbatim trace
│   │   ├── bayesian.rs             # Damped log-odds + chunk-stance deduplication
│   │   ├── policy.rs               # Deterministic Policy Ceiling v3
│   │   └── py_bridge.rs            # PyO3 #[pymodule] _core + #[pyclass(frozen)] EpistemicIndex
│   └── tests/
│       ├── fixtures/rust_golden_vectors_v3.json   # 24 frozen parity vectors (Contract v3.0.0)
│       ├── bayesian_parity.rs
│       ├── retrieval_parity.rs
│       └── stage_a_and_policy_parity.rs
├── src/epistemic_engine/           # PEP 561 typed Python package
│   ├── __init__.py
│   ├── py.typed
│   ├── _core.pyi                   # Complete static type stubs for compiled Rust extension
│   ├── core.py                     # Typed Python wrappers over epistemic_engine._core
│   ├── loader.py                   # .md / .txt / .pdf (pypdf) chunker
│   ├── schemas.py                  # Pydantic v2 audit & entailment schemas
│   ├── prompts.py                  # Locked v3.1 prompts & payload builders
│   ├── providers.py                # AuditClient Protocol + GeminiAuditClient + ReplayAuditClient
│   ├── pipeline.py                 # 8-stage orchestrator
│   └── cli.py                      # Manual `epistemic-audit` CLI
├── benchmarks/
│   └── bench_bm25.py               # Reproducible 3-tier 500-chunk latency benchmark
└── tests/                          # 0-API pytest suite (45 tests)
    ├── test_ffi_parity.py          # 24 golden vectors + ValueError safety + EpistemicIndex parity
    ├── test_stress_and_pdf.py      # 7 deterministic edge-case & real multi-page .pdf stress checks
    └── test_offline_e2e_replay.py  # Full 8-stage offline E2E_01-E2E_04 replay + CLI guards
```

---

## Development & Verification Approach

This repository was developed through **human-steered, AI-assisted engineering**: defining the epistemic failure modes (sycophancy, fact/value conflation, primary-source conflict, messy PDF misquotes) and directing iterative development from a Google Colab notebook into an installable Rust + Python package. Rather than relying on manual code inspection alone, every deterministic retrieval, PDF quote-canonicalization, Bayesian conflict, and policy-override invariant is locked behind automated offline contract tests (`cargo test` and `pytest`) runnable locally via `make verify`.
