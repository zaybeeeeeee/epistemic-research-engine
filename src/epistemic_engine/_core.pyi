from collections.abc import Sequence
from typing import Any

class EpistemicIndex:
    def __init__(self, chunks: Sequence[dict[str, Any]] | str) -> None: ...
    @staticmethod
    def from_json(chunks_json: str) -> EpistemicIndex: ...
    @property
    def trusted_count(self) -> int: ...
    @property
    def rejected_count(self) -> int: ...
    def __len__(self) -> int: ...
    def rejected_chunks(self) -> list[dict[str, Any]]: ...
    def query_top_k(
        self,
        query: str,
        top_k: int = 4,
        parent_weight: float = 0.30,
    ) -> list[dict[str, Any]]: ...
    def query(
        self,
        query: str,
        top_k: int = 4,
        parent_weight: float = 0.30,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]: ...
    def query_json(
        self,
        query: str,
        top_k: int = 4,
        parent_weight: float = 0.30,
    ) -> str: ...

def contract_version() -> str: ...
def tokenize_v2(text: str) -> list[str]: ...
def canonicalize_stage_a_text(text: str) -> str: ...
def retrieve_bm25_v3_json(
    query: str,
    chunks_json: str,
    top_k: int = 4,
    parent_weight: float = 0.30,
) -> str: ...
def stage_a_trace_claims_v3_json(
    claims_json: str,
    chunks_json: str,
) -> str: ...
def score_claim_bayesian_json(
    claim: str,
    evidence_json: str,
    prior: float = 0.50,
    damping: float = 0.50,
) -> str: ...
def enforce_pipeline_policy_v3_json(
    audit_json: str,
    verified_claims_json: str,
) -> str: ...
