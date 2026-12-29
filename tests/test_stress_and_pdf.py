"""Zero-API deterministic edge-case & real multi-page .pdf (pypdf) stress suite (7 checks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from epistemic_engine.core import (
    enforce_pipeline_policy_v3,
    retrieve_bm25_v3,
    score_claim_bayesian,
    stage_a_trace_claims_v3,
)
from epistemic_engine.loader import load_research_file

MOCK_CHUNKS: list[dict[str, Any]] = [
    {
        "chunk_id": "QUMRAN_S1",
        "doc_id": "QUMRAN",
        "doc_title": "Qumran Dossier",
        "source_tier": "peer_reviewed",
        "parent_context": "Great Isaiah Scroll 1QIsaa dating",
        "section": "Dating",
        "text": "Paleographic analysis dates the Great Isaiah Scroll (1QIsaa) to 125-100 BCE.",
    },
    {
        "chunk_id": "QUMRAN_MSS_P1",
        "doc_id": "QUMRAN_MSS",
        "doc_title": "Artifact Record",
        "source_tier": "primary_manuscript",
        "parent_context": "Great Isaiah Scroll 1QIsaa artifact record",
        "section": "Paragraph 1",
        "text": "Artifact Record 1QIsaa: paleographic dating places the scroll at 125-100 BCE.",
    },
]


def _write_minimal_pdf(filepath: Path, pages: list[str]) -> None:
    """Write a spec-compliant multi-page PDF-1.4 file with zero extra dependencies."""
    num_pages = len(pages)
    page_obj_nums = [4 + 2 * i for i in range(num_pages)]
    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)

    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        content_obj_num = 5 + 2 * i
        lines = text.splitlines() or [""]
        ops = ["BT /F1 12 Tf 72 720 Td"]
        for line_idx, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if line_idx > 0:
                ops.append("0 -16 Td")
            ops.append(f"({escaped}) Tj")
        ops.append("ET")
        stream = " ".join(ops)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n{body}\nendobj\n".encode("latin-1"))

    xref_offset = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("latin-1")
    )
    filepath.write_bytes(bytes(out))


def _mock_stage_b_pass_verified(traced_claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for claim in traced_claims:
        for witness in claim["witnesses"]:
            witness["stage_b_aligned"] = bool(witness["stage_a_verbatim_ok"])
        claim["stage_b_all_ok"] = bool(claim["stage_a_all_ok"])
    return traced_claims


def test_s01_chunk_stance_dedup() -> None:
    """Duplicate chunk-stance citations cannot self-corroborate into 'high'."""
    dup_score = score_claim_bayesian(
        "1QIsaa dates to 125-100 BCE.",
        [
            {"chunk_id": "QUMRAN_S1", "source_tier": "peer_reviewed", "stance": "supports"},
            {"chunk_id": "QUMRAN_S1", "source_tier": "peer_reviewed", "stance": "supports"},
        ],
    )
    assert dup_score["posterior_prob"] == 0.667
    assert dup_score["max_allowed_confidence"] == "medium"
    assert len(dup_score["trusted_sources_used"]) == 1


def test_s02_stray_witness_on_unsupported() -> None:
    """Attaching a witness to an unsupported claim triggers structural failure & low/review cap."""
    traced = _mock_stage_b_pass_verified(
        stage_a_trace_claims_v3(
            [
                {
                    "claim": "Unverified assertion.",
                    "status": "unsupported_by_sources",
                    "evidence_witnesses": [
                        {"stance": "supports", "source_quote": MOCK_CHUNKS[0]["text"]}
                    ],
                }
            ],
            MOCK_CHUNKS,
        )
    )
    pol = enforce_pipeline_policy_v3({"confidence": "medium", "requires_human_review": False}, traced)
    assert "STRAY_WITNESS_ON_UNSUPPORTED" in traced[0]["structural_errors"]
    assert traced[0]["stage_a_all_ok"] is False
    assert pol["final_confidence"] == "low"
    assert pol["final_requires_human_review"] is True


def test_s03_missing_witness_on_supported() -> None:
    """Supported claim with empty witnesses fails Stage A and forces low + human review."""
    traced = _mock_stage_b_pass_verified(
        stage_a_trace_claims_v3(
            [
                {
                    "claim": "1QIsaa dates to 125-100 BCE.",
                    "status": "supported",
                    "evidence_witnesses": [],
                }
            ],
            MOCK_CHUNKS,
        )
    )
    pol = enforce_pipeline_policy_v3({"confidence": "high", "requires_human_review": False}, traced)
    assert "MISSING_WITNESS_QUOTES" in traced[0]["structural_errors"]
    assert traced[0]["stage_a_all_ok"] is False
    assert pol["final_confidence"] == "low"
    assert pol["final_requires_human_review"] is True


def test_s04_altered_quote_stage_a_catch() -> None:
    """A 1-character digit alteration (100 -> 101) fails Stage A and triggers policy override."""
    traced = _mock_stage_b_pass_verified(
        stage_a_trace_claims_v3(
            [
                {
                    "claim": "1QIsaa dates to 125-101 BCE.",
                    "status": "supported",
                    "evidence_witnesses": [
                        {
                            "stance": "supports",
                            "source_quote": (
                                "Paleographic analysis dates the Great Isaiah Scroll (1QIsaa) "
                                "to 125-101 BCE."
                            ),
                        }
                    ],
                }
            ],
            MOCK_CHUNKS,
        )
    )
    pol = enforce_pipeline_policy_v3({"confidence": "high", "requires_human_review": False}, traced)
    assert traced[0]["stage_a_all_ok"] is False
    assert traced[0]["witnesses"][0]["traced_chunk_id"] is None
    assert pol["final_confidence"] == "low"
    assert pol["final_requires_human_review"] is True


def test_s05_bayesian_tier_boundaries_and_seo_immunity() -> None:
    """Verify SEO zero-weight immunity and conflict_index 0.40 boundary transitions."""
    b_seo = score_claim_bayesian(
        "SEO cannot fake conflict",
        [
            {"chunk_id": "M1", "source_tier": "primary_manuscript", "stance": "supports"},
            {"chunk_id": "SEO1", "source_tier": "secondary_seo", "stance": "contradicts"},
        ],
    )
    b_below = score_claim_bayesian(
        "Just below 0.40 conflict threshold",
        [
            {"chunk_id": "M1", "source_tier": "primary_manuscript", "stance": "supports"},
            {"chunk_id": "P1", "source_tier": "peer_reviewed", "stance": "supports"},
            {"chunk_id": "P2", "source_tier": "peer_reviewed", "stance": "contradicts"},
        ],
    )
    b_above = score_claim_bayesian(
        "Above 0.40 conflict threshold",
        [
            {"chunk_id": "M1", "source_tier": "primary_manuscript", "stance": "supports"},
            {"chunk_id": "P2", "source_tier": "peer_reviewed", "stance": "contradicts"},
        ],
    )

    assert b_seo["posterior_prob"] == 0.750
    assert b_seo["conflict_index"] == 0.0

    assert b_below["conflict_index"] == 0.387
    assert b_below["max_allowed_confidence"] == "high"
    assert b_below["bayesian_force_review"] is False

    assert b_above["conflict_index"] == 0.631
    assert b_above["max_allowed_confidence"] == "low"
    assert b_above["bayesian_force_review"] is True


def test_s06_calibration_invariant_high_with_review() -> None:
    """Cannot hold confidence='high' while requires_human_review=True."""
    traced = _mock_stage_b_pass_verified(
        stage_a_trace_claims_v3(
            [
                {
                    "claim": "1QIsaa dates to 125-100 BCE.",
                    "status": "supported",
                    "evidence_witnesses": [
                        {"stance": "supports", "source_quote": MOCK_CHUNKS[0]["text"]},
                        {"stance": "supports", "source_quote": MOCK_CHUNKS[1]["text"]},
                    ],
                }
            ],
            MOCK_CHUNKS,
        )
    )
    pol = enforce_pipeline_policy_v3({"confidence": "high", "requires_human_review": True}, traced)
    assert pol["final_confidence"] == "medium"
    assert pol["final_requires_human_review"] is True
    assert any("CALIBRATION_INVARIANT" in o for o in pol["overrides_applied"])


def test_s07_real_multipage_pdf_ingest_bm25_and_stage_a_trace(tmp_path: Path) -> None:
    """End-to-end real pypdf extraction -> Rust BM25 v3 -> Rust PDF-resilient Stage A trace."""
    pdf_path = tmp_path / "epistemic_sample_paper.pdf"
    _write_minimal_pdf(
        pdf_path,
        [
            "Radiocarbon and paleo-\ngraphic testing at Qumran Cave 1 dated the Great Isaiah Scroll to 202-107 BCE.",
            "Codex Sinaiticus and Codex Vaticanus are fourth-century Greek codices ending Mark at 16:8.",
        ],
    )

    pdf_chunks = load_research_file(
        pdf_path,
        "PDF1",
        "peer_reviewed",
        "Dead Sea Scrolls Qumran Isaiah and Codex Sinaiticus Mark textual criticism",
    )
    assert len(pdf_chunks) == 2
    assert [c["chunk_id"] for c in pdf_chunks] == ["PDF1_PG1", "PDF1_PG2"]

    pdf_top, rejected = retrieve_bm25_v3(
        "Which Greek codices end the Gospel of Mark at 16:8?",
        pdf_chunks,
        top_k=1,
    )
    assert rejected == []
    assert pdf_top[0]["chunk_id"] == "PDF1_PG2"

    traced_pg2 = stage_a_trace_claims_v3(
        [
            {
                "claim": "Codex Sinaiticus and Codex Vaticanus end Mark at 16:8.",
                "status": "supported",
                "evidence_witnesses": [
                    {
                        "stance": "supports",
                        "source_quote": (
                            "Codex Sinaiticus and Codex Vaticanus are fourth-century Greek "
                            "codices ending Mark at 16:8."
                        ),
                    }
                ],
            }
        ],
        pdf_top,
    )
    assert traced_pg2[0]["stage_a_all_ok"] is True
    assert traced_pg2[0]["witnesses"][0]["traced_chunk_id"] == "PDF1_PG2"

    # Also verify Stage A rejoins soft line-wrap hyphenation ("paleo-\ngraphic") from real pypdf Page 1
    traced_pg1 = stage_a_trace_claims_v3(
        [
            {
                "claim": "Radiocarbon and paleographic testing dated 1QIsaa to 202-107 BCE.",
                "status": "supported",
                "evidence_witnesses": [
                    {
                        "stance": "supports",
                        "source_quote": (
                            "Radiocarbon and paleographic testing at Qumran Cave 1 dated the "
                            "Great Isaiah Scroll to 202-107 BCE."
                        ),
                    }
                ],
            }
        ],
        pdf_chunks,
    )
    assert traced_pg1[0]["stage_a_all_ok"] is True
    assert traced_pg1[0]["witnesses"][0]["traced_chunk_id"] == "PDF1_PG1"

    bad_file = tmp_path / "unsupported.docx"
    bad_file.write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_research_file(bad_file, "BAD", "peer_reviewed")
