"""8-stage Epistemic Research Engine pipeline orchestrator wired to AuditClient + Rust core."""

from __future__ import annotations

import copy
from typing import Any

from epistemic_engine.core import (
    EpistemicIndex,
    enforce_pipeline_policy_v3,
    retrieve_bm25_v3,
    stage_a_trace_claims_v3,
)
from epistemic_engine.prompts import (
    SYSTEM_PROMPT_V3_1,
    WITNESS_ENTAILMENT_PROMPT_V3_1,
    build_stage4_user_payload,
    build_stage_b_payload,
)
from epistemic_engine.providers import AuditClient

_EXPECTED_RELATION_BY_STANCE = {
    "supports": "supports_or_entails",
    "contradicts": "contradicts_or_undermines",
}


def run_stage_b_entailment_v3(
    traced_claims: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
    client: AuditClient,
) -> tuple[list[dict[str, Any]], bool]:
    """Run Stage 6 blind entailment via AuditClient with 0-witness auto-skip.

    Returns ``(verified_claims, stage_b_api_called)``.
    """
    claims_out = copy.deepcopy(traced_claims)
    chunk_text_map = {ch["chunk_id"]: ch["text"] for ch in retrieved_chunks}

    candidates: list[tuple[str, dict[str, Any], str]] = [
        (claim["claim"], witness, chunk_text_map.get(witness["traced_chunk_id"], ""))
        for claim in claims_out
        for witness in claim["witnesses"]
        if witness["stage_a_verbatim_ok"]
    ]

    if not candidates:
        for claim in claims_out:
            claim["stage_b_all_ok"] = bool(claim["stage_a_all_ok"])
        return claims_out, False

    payload = build_stage_b_payload(candidates)
    parsed = client.run_stage_b_entailment(payload, WITNESS_ENTAILMENT_PROMPT_V3_1)
    verdict_map = {v.witness_id: v for v in parsed.verdicts}

    for claim in claims_out:
        for witness in claim["witnesses"]:
            wid = witness["witness_id"]
            if witness["stage_a_verbatim_ok"] and wid in verdict_map:
                verdict = verdict_map[wid]
                witness["stage_b_verdict"] = verdict.logical_relation
                witness["stage_b_aligned"] = (
                    _EXPECTED_RELATION_BY_STANCE[witness["stance"]] == verdict.logical_relation
                )
                witness["stage_b_reason"] = verdict.reasoning
            else:
                witness["stage_b_verdict"] = "blocked_at_stage_a"
                witness["stage_b_aligned"] = False
                witness["stage_b_reason"] = "Quote failed Stage A verbatim substring verification."

        claim["stage_b_all_ok"] = bool(
            claim["stage_a_all_ok"] and all(w["stage_b_aligned"] for w in claim["witnesses"])
        )

    return claims_out, True


def run_epistemic_pipeline(
    query: str,
    chunks: list[dict[str, Any]] | EpistemicIndex,
    client: AuditClient,
    top_k: int = 4,
    parent_weight: float = 0.30,
) -> dict[str, Any]:
    """Execute Stages 2-8 on pre-loaded chunks or a stateful EpistemicIndex."""
    # Stages 2 & 3: Primary-Source Gate + Field-Weighted BM25 v3 (Rust)
    if isinstance(chunks, EpistemicIndex):
        retrieved, rejected = chunks.query(
            query,
            top_k=top_k,
            parent_weight=parent_weight,
        )
    else:
        retrieved, rejected = retrieve_bm25_v3(
            query,
            chunks,
            top_k=top_k,
            parent_weight=parent_weight,
        )

    # Stage 4: Structured Multi-Witness Main Audit (AuditClient)
    user_payload = build_stage4_user_payload(query, retrieved)
    audit_obj = client.run_main_audit(user_payload, SYSTEM_PROMPT_V3_1)
    audit_dict = audit_obj.model_dump()

    # Stage 5: PDF-Resilient Stage A Verbatim Trace & Structural Checks (Rust)
    traced = stage_a_trace_claims_v3(audit_dict["empirical_claims"], retrieved)

    # Stage 6: Blind Evidential Entailment Judge with Coreference + Auto-Skip (AuditClient)
    verified, stage_b_called = run_stage_b_entailment_v3(traced, retrieved, client)

    # Stages 7 & 8: Damped Bayesian Multi-Witness Scoring + Policy Ceiling v3 (Rust)
    policy = enforce_pipeline_policy_v3(audit_dict, verified)

    return {
        "query": query,
        "blocked_sources": [f"{r['chunk_id']} ({r['source_tier']})" for r in rejected],
        "retrieved_chunks": [
            {
                "chunk_id": c["chunk_id"],
                "tier": c["source_tier"],
                "score": c["bm25_score"],
                "section": c["section"],
            }
            for c in retrieved
        ],
        "verified_claims": verified,
        "stage_b_api_called": stage_b_called,
        "policy_result": policy,
        "audit": audit_dict,
    }
