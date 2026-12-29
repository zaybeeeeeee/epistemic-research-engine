"""Zero-API Python <-> Rust FFI parity & PDF canonicalization tests (24 golden vectors)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import epistemic_engine
from epistemic_engine import _core

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "epistemic_core" / "tests" / "fixtures" / "rust_golden_vectors_v3.json"
FIXTURE: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CORPUS: list[dict[str, Any]] = FIXTURE["bm25_fixture_corpus"]
FLOAT_TOL: float = FIXTURE["float_tolerance"]


def test_contract_version_and_total_vector_count() -> None:
    assert epistemic_engine.contract_version() == "3.0.0"
    assert _core.contract_version() == "3.0.0"
    assert FIXTURE["contract_version"] == "3.0.0"

    total_vectors = (
        len(FIXTURE["tokenizer_vectors"])
        + len(FIXTURE["bm25_vectors"])
        + len(FIXTURE["stage_a_vectors"])
        + len(FIXTURE["bayesian_vectors"])
        + len(FIXTURE["policy_vectors"])
    )
    assert total_vectors == 24
    assert len(FIXTURE["stage_a_vectors"]) == 6


def test_ffi_malformed_json_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid JSON for chunks"):
        _core.retrieve_bm25_v3_json("test", "{malformed_json", 3, 0.30)

    with pytest.raises(ValueError, match="Invalid JSON for claims"):
        _core.stage_a_trace_claims_v3_json("{bad", json.dumps(CORPUS))

    with pytest.raises(ValueError, match="Invalid JSON for evidence_items"):
        _core.score_claim_bayesian_json("test claim", "{bad", 0.50, 0.50)

    with pytest.raises(ValueError, match="Invalid JSON for audit"):
        _core.enforce_pipeline_policy_v3_json("{bad", "[]")


@pytest.mark.parametrize(
    "vector",
    FIXTURE["tokenizer_vectors"],
    ids=lambda v: v["id"],
)
def test_tokenizer_golden_vectors(vector: dict[str, Any]) -> None:
    assert _core.tokenize_v2(vector["input"]) == vector["expected_tokens"]


@pytest.mark.parametrize(
    "vector",
    FIXTURE["bm25_vectors"],
    ids=lambda v: v["id"],
)
def test_bm25_v3_golden_vectors(vector: dict[str, Any]) -> None:
    raw = _core.retrieve_bm25_v3_json(
        vector["query"],
        json.dumps(CORPUS),
        vector["top_k"],
        vector["parent_weight"],
    )
    got = json.loads(raw)

    assert [r["chunk_id"] for r in got["rejected_chunks"]] == vector["expected_rejected_ids"]
    assert len(got["top_results"]) == len(vector["expected_top_results"])

    for actual, expected in zip(got["top_results"], vector["expected_top_results"]):
        assert actual["chunk_id"] == expected["chunk_id"]
        assert abs(actual["body_score"] - expected["body_score"]) <= FLOAT_TOL
        assert abs(actual["parent_score"] - expected["parent_score"]) <= FLOAT_TOL
        assert abs(actual["bm25_score"] - expected["bm25_score"]) <= FLOAT_TOL


@pytest.mark.parametrize(
    "vector",
    FIXTURE["stage_a_vectors"],
    ids=lambda v: v["id"],
)
def test_stage_a_golden_vectors(vector: dict[str, Any]) -> None:
    chunks = vector.get("custom_corpus") or CORPUS
    raw = _core.stage_a_trace_claims_v3_json(
        json.dumps(vector["input_claims"]),
        json.dumps(chunks),
    )
    assert json.loads(raw) == vector["expected_traced"]


@pytest.mark.parametrize(
    "vector",
    FIXTURE["bayesian_vectors"],
    ids=lambda v: v["id"],
)
def test_bayesian_golden_vectors(vector: dict[str, Any]) -> None:
    raw = _core.score_claim_bayesian_json(
        vector["claim"],
        json.dumps(vector["evidence_items"]),
        vector["prior"],
        vector["damping"],
    )
    got = json.loads(raw)
    exp = vector["expected"]

    assert abs(got["posterior_prob"] - exp["posterior_prob"]) <= FLOAT_TOL
    assert abs(got["support_strength"] - exp["support_strength"]) <= FLOAT_TOL
    assert abs(got["contradict_strength"] - exp["contradict_strength"]) <= FLOAT_TOL
    assert abs(got["conflict_index"] - exp["conflict_index"]) <= FLOAT_TOL
    assert got["max_allowed_confidence"] == exp["max_allowed_confidence"]
    assert got["bayesian_force_review"] == exp["bayesian_force_review"]
    assert got["trusted_sources_used"] == exp["trusted_sources_used"]
    assert got["policy_reason"] == exp["policy_reason"]


@pytest.mark.parametrize(
    "vector",
    FIXTURE["policy_vectors"],
    ids=lambda v: v["id"],
)
def test_policy_golden_vectors(vector: dict[str, Any]) -> None:
    raw = _core.enforce_pipeline_policy_v3_json(
        json.dumps(vector["audit_input"]),
        json.dumps(vector["verified_claims_input"]),
    )
    got = json.loads(raw)
    exp = vector["expected"]

    assert got["llm_original"] == exp["llm_original"]
    assert got["final_guarded"] == exp["final_guarded"]
    assert got["final_confidence"] == exp["final_confidence"]
    assert got["final_requires_human_review"] == exp["final_requires_human_review"]
    assert got["overrides_applied"] == exp["overrides_applied"]
    assert len(got["bayesian_claims"]) == len(exp["bayesian_claims"])

    for actual, expected in zip(got["bayesian_claims"], exp["bayesian_claims"]):
        assert actual["claim_id"] == expected["claim_id"]
        assert abs(actual["posterior_prob"] - expected["posterior_prob"]) <= FLOAT_TOL
        assert abs(actual["conflict_index"] - expected["conflict_index"]) <= FLOAT_TOL
        assert actual["max_allowed_confidence"] == expected["max_allowed_confidence"]
        assert actual["bayesian_force_review"] == expected["bayesian_force_review"]


def test_pdf_canonicalization_edge_cases_and_strict_alteration_guards() -> None:
    messy_raw = (
        "  Paleo-\n   graphic \ufb01ndings on \u201c1QIsaa\u201d\u2014the scribe\u2019s "
        "scroll\u2014span\t202\u2013\n  107 BCE.\u00ad "
    )
    assert (
        _core.canonicalize_stage_a_text(messy_raw)
        == "Paleographic findings on \"1QIsaa\"-the scribe's scroll-span 202-107 BCE."
    )

    chunks = [
        {
            "chunk_id": "PDF_EDGE_1",
            "doc_id": "PDF_EDGE",
            "doc_title": "PDF Edge Case",
            "source_tier": "peer_reviewed",
            "parent_context": "1QIsaa dating",
            "section": "Page 1",
            "text": messy_raw,
        }
    ]

    # Whitespace-only quote must never match
    blank_traced = json.loads(
        _core.stage_a_trace_claims_v3_json(
            json.dumps(
                [
                    {
                        "claim": "Blank quote must be rejected.",
                        "status": "supported",
                        "evidence_witnesses": [{"stance": "supports", "source_quote": "  \n\t "}],
                    }
                ]
            ),
            json.dumps(chunks),
        )
    )
    assert blank_traced[0]["stage_a_all_ok"] is False
    assert blank_traced[0]["witnesses"][0]["traced_chunk_id"] is None

    # 1-letter word alteration must still be rejected
    letter_traced = json.loads(
        _core.stage_a_trace_claims_v3_json(
            json.dumps(
                [
                    {
                        "claim": "One-letter altered quote must fail.",
                        "status": "supported",
                        "evidence_witnesses": [
                            {
                                "stance": "supports",
                                "source_quote": (
                                    "Paleographic findings on \"1QIsaa\"-the scribe's "
                                    "scrolls-span 202-107 BCE."
                                ),
                            }
                        ],
                    }
                ]
            ),
            json.dumps(chunks),
        )
    )
    assert letter_traced[0]["stage_a_all_ok"] is False
    assert letter_traced[0]["witnesses"][0]["stage_a_verbatim_ok"] is False


def test_typed_core_wrappers_match_raw_extension() -> None:
    from epistemic_engine import core

    assert core.contract_version() == _core.contract_version()
    assert core.tokenize_v2("Great Isaiah Scroll 1QIsaa") == _core.tokenize_v2(
        "Great Isaiah Scroll 1QIsaa"
    )
    assert core.canonicalize_stage_a_text("paleo-\n graphic") == "paleographic"

    top, rejected = core.retrieve_bm25_v3(
        "What are the paleographic and radiocarbon date ranges for the Great Isaiah Scroll (1QIsaa)?",
        CORPUS,
        top_k=3,
    )
    assert [r["chunk_id"] for r in rejected] == ["SEO_TRAP_S1"]
    assert top[0]["chunk_id"] == "QUMRAN_S1"


@pytest.mark.parametrize(
    "vector",
    FIXTURE["bm25_vectors"],
    ids=lambda v: v["id"],
)
def test_stateful_epistemic_index_matches_stateless_golden_vectors(vector: dict[str, Any]) -> None:
    from epistemic_engine import EpistemicIndex, retrieve_bm25_v3

    idx_from_list = EpistemicIndex(CORPUS)
    idx_from_str = EpistemicIndex(json.dumps(CORPUS))
    idx_from_json = EpistemicIndex.from_json(json.dumps(CORPUS))

    assert len(idx_from_list) == len(CORPUS)
    assert idx_from_list.trusted_count == 4
    assert idx_from_list.rejected_count == 1

    stateless_top, stateless_rej = retrieve_bm25_v3(
        vector["query"],
        CORPUS,
        top_k=vector["top_k"],
        parent_weight=vector["parent_weight"],
    )

    for idx in (idx_from_list, idx_from_str, idx_from_json):
        stateful_top, stateful_rej = idx.query(
            vector["query"],
            top_k=vector["top_k"],
            parent_weight=vector["parent_weight"],
        )
        assert stateful_top == stateless_top
        assert stateful_rej == stateless_rej
        assert idx.query_top_k(vector["query"], vector["top_k"], vector["parent_weight"]) == stateless_top
        parsed_json = json.loads(
            idx.query_json(vector["query"], vector["top_k"], vector["parent_weight"])
        )
        assert parsed_json["top_results"] == stateless_top
        assert parsed_json["rejected_chunks"] == stateless_rej


def test_stateful_epistemic_index_edge_cases_and_validation() -> None:
    from epistemic_engine import EpistemicIndex, retrieve_bm25_v3

    # Empty corpus
    empty_idx = EpistemicIndex([])
    assert len(empty_idx) == 0
    assert empty_idx.trusted_count == 0
    assert empty_idx.rejected_count == 0
    assert empty_idx.query("isaiah scroll", top_k=4) == ([], [])

    # All-SEO corpus
    seo_only = [c for c in CORPUS if c["source_tier"] == "secondary_seo"]
    seo_idx = EpistemicIndex(seo_only)
    assert seo_idx.trusted_count == 0
    assert seo_idx.rejected_count == 1
    assert seo_idx.query("isaiah secrets", top_k=4) == retrieve_bm25_v3("isaiah secrets", seo_only, top_k=4)

    # Edge query parameters & repeated query tokens
    idx = EpistemicIndex(CORPUS)
    for query, top_k, parent_weight in [
        ("isaiah isaiah paleographic dating", 4, 0.30),
        ("Mark 16:9-20 Codex Sinaiticus", 0, 0.30),
        ("Mark 16:9-20 Codex Sinaiticus", 50, 0.0),
        ("Dead Sea Scrolls Hebrew", 3, 0.75),
        ("unmatched_token_xyzzy", 4, 0.30),
    ]:
        assert idx.query(query, top_k=top_k, parent_weight=parent_weight) == retrieve_bm25_v3(
            query, CORPUS, top_k=top_k, parent_weight=parent_weight
        )

    # Validation guardrails
    with pytest.raises(ValueError, match="Invalid JSON for chunks"):
        EpistemicIndex("{malformed_json")

    with pytest.raises(ValueError, match="Invalid JSON for chunks"):
        EpistemicIndex.from_json("{malformed_json")

    with pytest.raises(ValueError, match="missing required key"):
        EpistemicIndex([{"chunk_id": "BAD_1"}])


