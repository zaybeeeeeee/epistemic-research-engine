"""Reproducible 3-tier 500-chunk Field-Weighted BM25 v3 latency benchmark (0 API calls).

Compares identical retrieval outputs across:
  1. Pure Python reference implementation (Contract v3.0.0)
  2. Stateless Rust PyO3 JSON FFI (epistemic_engine.retrieve_bm25_v3)
  3. Stateful Rust #[pyclass] EpistemicIndex (pre-gated, pre-tokenized, precomputed IDF postings)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from epistemic_engine import EpistemicIndex, retrieve_bm25_v3

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "epistemic_core" / "tests" / "fixtures" / "rust_golden_vectors_v3.json"

BENCH_QUERY = (
    "What are the paleographic and radiocarbon date ranges for the Great Isaiah Scroll (1QIsaa)?"
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "by", "that", "this", "it", "as",
    "from", "what", "how", "why", "did", "do", "does", "not", "their", "they",
}

ALLOWED_TIERS = (
    "primary_manuscript",
    "primary_text",
    "peer_reviewed",
    "historical_secondary",
)


def _py_normalize_word(word: str) -> str:
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _py_tokenize_v2(text: str) -> list[str]:
    raw_words = re.findall(r"[a-z0-9]+", text.lower())
    unigrams = [_py_normalize_word(w) for w in raw_words if w not in STOPWORDS and len(w) > 1]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def _py_bm25_field_scores(
    query_tokens: list[str],
    field_docs: list[list[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(field_docs)
    avg_len = sum(len(d) for d in field_docs) / n_docs if n_docs else 1.0

    doc_freq: Counter[str] = Counter()
    for tokens in field_docs:
        for unique_token in set(tokens):
            doc_freq[unique_token] += 1

    scores: list[float] = []
    for tokens in field_docs:
        tf_counts = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in query_tokens:
            if term not in tf_counts:
                continue
            df = doc_freq[term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            tf = tf_counts[term]
            phrase_boost = 1.5 if "_" in term else 1.0
            score += (
                phrase_boost
                * idf
                * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / avg_len))))
            )
        scores.append(score)
    return scores


def py_retrieve_bm25_v3(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
    parent_weight: float = 0.30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pure Python Contract v3.0.0 reference retriever."""
    trusted = [c for c in chunks if c["source_tier"] in ALLOWED_TIERS]
    rejected = [c for c in chunks if c["source_tier"] not in ALLOWED_TIERS]

    query_tokens = _py_tokenize_v2(query)
    body_docs = [_py_tokenize_v2(f"{c['section']} {c['text']}") for c in trusted]
    parent_docs = [_py_tokenize_v2(c.get("parent_context", "")) for c in trusted]

    body_scores = _py_bm25_field_scores(query_tokens, body_docs)
    parent_scores = _py_bm25_field_scores(query_tokens, parent_docs)

    scored = []
    for chunk, b_score, p_score in zip(trusted, body_scores, parent_scores):
        weighted_parent = parent_weight * p_score
        total = b_score + weighted_parent
        scored.append(
            {
                **chunk,
                "body_score": round(b_score, 3),
                "parent_score": round(weighted_parent, 3),
                "bm25_score": round(total, 3),
            }
        )

    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:top_k], rejected


def build_500_chunk_corpus() -> list[dict[str, Any]]:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    base_corpus: list[dict[str, Any]] = fixture["bm25_fixture_corpus"]
    bench_corpus: list[dict[str, Any]] = []
    for i in range(100):
        for ch in base_corpus:
            bench_corpus.append({**ch, "chunk_id": f"{ch['chunk_id']}_B{i}"})
    return bench_corpus


def run_benchmark(runs: int = 25, top_k: int = 5, parent_weight: float = 0.30) -> dict[str, Any]:
    corpus = build_500_chunk_corpus()
    index = EpistemicIndex(corpus)

    # Strict 3-way parity check before timing
    py_out = py_retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
    stateless_out = retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
    stateful_out = index.query(BENCH_QUERY, top_k=top_k, parent_weight=parent_weight)

    assert stateless_out == py_out, "Stateless Rust output diverged from pure Python!"
    assert stateful_out == py_out, "Stateful EpistemicIndex output diverged from pure Python!"

    # Measure one-time index construction time
    build_times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = EpistemicIndex(corpus)
        build_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Warm-up query tiers
    py_retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
    retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
    index.query(BENCH_QUERY, top_k=top_k, parent_weight=parent_weight)
    index.query_top_k(BENCH_QUERY, top_k=top_k, parent_weight=parent_weight)

    py_times_ms: list[float] = []
    stateless_times_ms: list[float] = []
    stateful_full_times_ms: list[float] = []
    stateful_topk_times_ms: list[float] = []

    for _ in range(runs):
        t0 = time.perf_counter()
        py_retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
        py_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        retrieve_bm25_v3(BENCH_QUERY, corpus, top_k=top_k, parent_weight=parent_weight)
        stateless_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        index.query(BENCH_QUERY, top_k=top_k, parent_weight=parent_weight)
        stateful_full_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        index.query_top_k(BENCH_QUERY, top_k=top_k, parent_weight=parent_weight)
        stateful_topk_times_ms.append((time.perf_counter() - t0) * 1000.0)

    py_med = statistics.median(py_times_ms)
    stateless_med = statistics.median(stateless_times_ms)
    stateful_full_med = statistics.median(stateful_full_times_ms)
    stateful_topk_med = statistics.median(stateful_topk_times_ms)
    build_med = statistics.median(build_times_ms)

    break_even_vs_python = max(1, math.ceil(build_med / max(py_med - stateful_full_med, 1e-9)))
    break_even_vs_stateless = max(
        1, math.ceil(build_med / max(stateless_med - stateful_full_med, 1e-9))
    )

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
        },
        "workload": {
            "total_chunks": len(corpus),
            "trusted_chunks": index.trusted_count,
            "blocked_seo_chunks": index.rejected_count,
            "top_k": top_k,
            "parent_weight": parent_weight,
            "runs": runs,
            "parity_verified": True,
        },
        "median_ms": {
            "tier1_pure_python": round(py_med, 4),
            "tier2_stateless_rust_pyo3": round(stateless_med, 4),
            "tier3_stateful_rust_query": round(stateful_full_med, 4),
            "tier3_stateful_rust_query_top_k": round(stateful_topk_med, 4),
            "index_build_once": round(build_med, 4),
        },
        "speedup_vs_python": {
            "tier2_stateless_rust_pyo3": round(py_med / stateless_med, 2),
            "tier3_stateful_rust_query": round(py_med / stateful_full_med, 2),
            "tier3_stateful_rust_query_top_k": round(py_med / stateful_topk_med, 2),
        },
        "speedup_stateful_vs_stateless": {
            "query": round(stateless_med / stateful_full_med, 2),
            "query_top_k": round(stateless_med / stateful_topk_med, 2),
        },
        "amortized_break_even_queries": {
            "vs_pure_python": break_even_vs_python,
            "vs_stateless_rust": break_even_vs_stateless,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3-tier 500-chunk BM25 v3 latency benchmark.")
    parser.add_argument("--runs", type=int, default=25, help="Timed runs per tier (default: 25).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args()

    report = run_benchmark(runs=args.runs)
    if args.as_json:
        print(json.dumps(report, indent=2))
        return 0

    m = report["median_ms"]
    sp = report["speedup_vs_python"]
    ss = report["speedup_stateful_vs_stateless"]
    be = report["amortized_break_even_queries"]
    w = report["workload"]
    env = report["environment"]

    print("=" * 84)
    print(
        f"500-CHUNK BM25 V3 3-TIER BENCHMARK ({w['runs']}-RUN MEDIAN | "
        f"{env['platform']} | Python {env['python']})"
    )
    print(
        f"Corpus: {w['total_chunks']} chunks ({w['trusted_chunks']} trusted, "
        f"{w['blocked_seo_chunks']} secondary_seo blocked) | top_k={w['top_k']} | "
        f"3-way parity: PASS"
    )
    print("=" * 84)
    print(f"  Tier 1 — Pure Python (py_retrieve_bm25_v3)          : {m['tier1_pure_python']:8.3f} ms  (1.0x baseline)")
    print(
        f"  Tier 2 — Stateless Rust PyO3 (JSON dumps/loads)     : {m['tier2_stateless_rust_pyo3']:8.3f} ms  "
        f"({sp['tier2_stateless_rust_pyo3']:.1f}x vs Python)"
    )
    print(
        f"  Tier 3 — Stateful Rust EpistemicIndex.query(...)    : {m['tier3_stateful_rust_query']:8.3f} ms  "
        f"({sp['tier3_stateful_rust_query']:.1f}x vs Python | {ss['query']:.1f}x vs Stateless Rust)"
    )
    print(
        f"  Tier 3 — Stateful Rust EpistemicIndex.query_top_k() : {m['tier3_stateful_rust_query_top_k']:8.3f} ms  "
        f"({sp['tier3_stateful_rust_query_top_k']:.1f}x vs Python | {ss['query_top_k']:.1f}x vs Stateless Rust)"
    )
    print("-" * 84)
    print(
        f"  One-time EpistemicIndex(500 chunks) build latency   : {m['index_build_once']:8.3f} ms  "
        f"(break-even: {be['vs_pure_python']} query vs Python, {be['vs_stateless_rust']} queries vs Stateless)"
    )
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
