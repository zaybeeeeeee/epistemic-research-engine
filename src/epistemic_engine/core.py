"""Thin typed Python wrappers around the compiled Rust extension (epistemic_engine._core)."""

from __future__ import annotations

import json
from typing import Any

from epistemic_engine import _core
from epistemic_engine._core import EpistemicIndex


def contract_version() -> str:
    """Return the frozen deterministic verification contract version."""
    return _core.contract_version()


def tokenize_v2(text: str) -> list[str]:
    """Run Rust Tokenizer v2 (lowercase ASCII alnum, stopword filter, suffix norm, bigrams)."""
    return _core.tokenize_v2(text)


def canonicalize_stage_a_text(text: str) -> str:
    """Normalize PDF formatting noise (line-wrap hyphens, ligatures, quotes, dashes, whitespace)."""
    return _core.canonicalize_stage_a_text(text)


def retrieve_bm25_v3(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 4,
    parent_weight: float = 0.30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Rust Primary-Source Gate + Field-Weighted BM25 v3 retrieval.

    Returns ``(top_results, rejected_chunks)``.
    """
    raw = _core.retrieve_bm25_v3_json(query, json.dumps(chunks), top_k, parent_weight)
    parsed: dict[str, Any] = json.loads(raw)
    return parsed["top_results"], parsed["rejected_chunks"]


def stage_a_trace_claims_v3(
    claims: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run Rust Stage A PDF-resilient verbatim quote tracing & structural checks."""
    raw = _core.stage_a_trace_claims_v3_json(
        json.dumps(claims),
        json.dumps(retrieved_chunks),
    )
    parsed: list[dict[str, Any]] = json.loads(raw)
    return parsed


def score_claim_bayesian(
    claim: str,
    evidence_items: list[dict[str, Any]],
    prior: float = 0.50,
    damping: float = 0.50,
) -> dict[str, Any]:
    """Run Rust Damped Bayesian log-odds scorer with chunk-stance deduplication."""
    raw = _core.score_claim_bayesian_json(
        claim,
        json.dumps(evidence_items),
        prior,
        damping,
    )
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


def enforce_pipeline_policy_v3(
    audit_dict: dict[str, Any],
    verified_claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run Rust deterministic Policy Ceiling v3 override engine."""
    raw = _core.enforce_pipeline_policy_v3_json(
        json.dumps(audit_dict),
        json.dumps(verified_claims),
    )
    parsed: dict[str, Any] = json.loads(raw)
    return parsed
