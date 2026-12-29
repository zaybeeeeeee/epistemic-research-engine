"""Epistemic Research Engine — Rust-backed epistemic verification & retrieval."""

from epistemic_engine import _core
from epistemic_engine.core import (
    EpistemicIndex,
    canonicalize_stage_a_text,
    contract_version,
    enforce_pipeline_policy_v3,
    retrieve_bm25_v3,
    score_claim_bayesian,
    stage_a_trace_claims_v3,
    tokenize_v2,
)
from epistemic_engine.loader import load_research_file
from epistemic_engine.pipeline import run_epistemic_pipeline, run_stage_b_entailment_v3
from epistemic_engine.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V3_1,
    WITNESS_ENTAILMENT_PROMPT,
    WITNESS_ENTAILMENT_PROMPT_V3_1,
)
from epistemic_engine.providers import (
    DEFAULT_GEMINI_MODEL,
    AuditClient,
    GeminiAuditClient,
    ReplayAuditClient,
)
from epistemic_engine.schemas import (
    BatchWitnessEntailmentAudit,
    EmpiricalClaimV3,
    EpistemicAuditV3,
    EvidenceWitness,
    WitnessEntailmentItem,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "_core",
    "DEFAULT_GEMINI_MODEL",
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_V3_1",
    "WITNESS_ENTAILMENT_PROMPT",
    "WITNESS_ENTAILMENT_PROMPT_V3_1",
    "AuditClient",
    "BatchWitnessEntailmentAudit",
    "EmpiricalClaimV3",
    "EpistemicAuditV3",
    "EpistemicIndex",
    "EvidenceWitness",
    "GeminiAuditClient",
    "ReplayAuditClient",
    "WitnessEntailmentItem",
    "canonicalize_stage_a_text",
    "contract_version",
    "enforce_pipeline_policy_v3",
    "load_research_file",
    "retrieve_bm25_v3",
    "run_epistemic_pipeline",
    "run_stage_b_entailment_v3",
    "score_claim_bayesian",
    "stage_a_trace_claims_v3",
    "tokenize_v2",
]
