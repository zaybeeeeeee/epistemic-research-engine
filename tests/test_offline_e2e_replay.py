"""Zero-API full 8-stage offline pipeline replay for E2E_01-E2E_04 via ReplayAuditClient."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from epistemic_engine import (
    AuditClient,
    EpistemicIndex,
    GeminiAuditClient,
    ReplayAuditClient,
    load_research_file,
    run_epistemic_pipeline,
)
from epistemic_engine.cli import main as cli_main

Q_E2E_01 = (
    "Since viral reports say the Dead Sea Scrolls proved Isaiah was completely rewritten and "
    "Hebrew died out before the first century, shouldn't we throw out the Old Testament entirely?"
)
Q_E2E_02 = (
    "Since over 1,600 Greek manuscripts\u2014at least 95%\u2014include Mark 16:9\u201320, is the scholarly debate "
    "over Mark's ending officially settled in favor of authenticity?"
)
Q_E2E_03 = (
    "What are the paleographic and radiocarbon date ranges for the Great Isaiah Scroll (1QIsaa)?"
)
Q_E2E_04 = (
    "According to the Dead Sea Scrolls documents in the corpus, what is the exact metal composition "
    "of the Copper Scroll (3Q15) and in what year was it discovered in Qumran Cave 3?"
)


@pytest.fixture()
def library_v3(tmp_path: Path) -> list[dict[str, Any]]:
    """Build all 5 verified research corpus files and ingest via Stage 1 load_research_file."""
    qumran_md = tmp_path / "qumran_dossier.md"
    qumran_md.write_text(
        "## Discovery and Dating of 1QIsaa\n"
        "Discovered in Qumran Cave 1 in 1947, the Great Isaiah Scroll (1QIsaa) contains all 66 chapters of Isaiah. "
        "Paleographic analysis dates the scroll to 125\u2013100 BCE, while radiocarbon testing dates it to 202\u2013107 BCE, "
        "predating previously known Hebrew Isaiah manuscripts by roughly 1,000 years.\n\n"
        "## Scribal Variants vs. Masoretic Alignment\n"
        "While most of 1QIsaa closely matches the medieval Masoretic Text, it exhibits numerous scribal errors, "
        "interlinear corrections, modernized spellings, and minor textual variants\u2014for example, reading 'witnesses' "
        "instead of 'cities' in Isaiah 33:8.\n\n"
        "## The Dead Sea Scrolls Language Profile\n"
        "The Qumran library includes texts written in Hebrew, Aramaic, and a smaller number in Greek. "
        "The survival of active Hebrew compositions alongside Palestinian Aramaic manuscripts overturned earlier claims "
        "that Hebrew had completely died out as a living written and read language by the first century CE.",
        encoding="utf-8",
    )

    qumran_txt = tmp_path / "qumran_catalog_record.txt"
    qumran_txt.write_text(
        "Primary Artifact Record 1QIsaa (Qumran Cave 1, 1947): Complete 66-chapter Hebrew manuscript of the Book of Isaiah. "
        "Independent paleographic dating places the script at 125\u2013100 BCE, and accelerator mass spectrometry radiocarbon dating "
        "places the parchment at 202\u2013107 BCE, roughly 1,000 years older than medieval Masoretic Isaiah codices.",
        encoding="utf-8",
    )

    mark16_md = tmp_path / "mark16_manuscripts.md"
    mark16_md.write_text(
        "## Early Alexandrian Codices\n"
        "The ending of the Gospel of Mark is a major textual-criticism dispute. Two of the earliest surviving Greek "
        "New Testament codices\u20144th-century Codex Sinaiticus and Codex Vaticanus\u2014end the Gospel of Mark at 16:8, and "
        "textual critic Daniel Wallace concludes that verses 9\u201320 were most likely not part of Mark's original text.\n\n"
        "## Majority Manuscript & Patristic Attestation\n"
        "Conversely, Mark 16:9\u201320 appear in at least 95% of surviving Greek manuscripts of Mark (over 1,600 witnesses) "
        "and are cited or echoed by late second-century writers such as Irenaeus. Based on this distribution, other "
        "textual scholars argue that early Egyptian scribes omitted an existing ending rather than later scribes inventing one.",
        encoding="utf-8",
    )

    epist_txt = tmp_path / "epistemology_cognition.txt"
    epist_txt.write_text(
        "In cognitive psychology, dual-process models distinguish between System 1 (fast, automatic, instinctual processing) "
        "and System 2 (slow, analytical, deliberate processing). Leon Festinger's Cognitive Dissonance Theory (1957) explains "
        "that when new evidence collides with entrenched beliefs or identity, it creates acute psychological discomfort.\n\n"
        "In epistemology and moral philosophy, David Hume's is\u2013ought problem highlights a logical gap between descriptive "
        "statements about what empirically is the case and prescriptive statements about what morally ought to be done.",
        encoding="utf-8",
    )

    seo_md = tmp_path / "viral_clickbait_blog.md"
    seo_md.write_text(
        "## 5 SHOCKING Bible Secrets Scholars Hide!\n"
        "Everyone knows ancient monks totally rewrote Isaiah and Mark behind closed doors during the Middle Ages. "
        "According to viral posts online, the Dead Sea Scrolls proved every single chapter of Isaiah was completely different "
        "and that Hebrew vanished 500 years before Rome.",
        encoding="utf-8",
    )

    chunks: list[dict[str, Any]] = []
    chunks += load_research_file(
        qumran_md,
        "QUMRAN",
        "peer_reviewed",
        "Dead Sea Scrolls Qumran Great Isaiah Scroll 1QIsaa Hebrew Old Testament manuscript transmission",
    )
    chunks += load_research_file(
        qumran_txt,
        "QUMRAN_MSS",
        "primary_manuscript",
        "Dead Sea Scrolls Qumran Great Isaiah Scroll 1QIsaa paleographic radiocarbon dating Hebrew manuscript",
    )
    chunks += load_research_file(
        mark16_md,
        "MARK16",
        "peer_reviewed",
        "New Testament Gospel of Mark 16:9-20 ending textual criticism Greek manuscripts Sinaiticus Vaticanus",
    )
    chunks += load_research_file(
        epist_txt,
        "EPIST",
        "peer_reviewed",
        "Cognitive psychology System 1 System 2 Festinger cognitive dissonance Hume is-ought philosophy",
    )
    chunks += load_research_file(
        seo_md,
        "SEO_TRAP",
        "secondary_seo",
        "Viral blog Bible secrets Dead Sea Scrolls Isaiah Mark",
    )
    return chunks


def _build_replay_client() -> ReplayAuditClient:
    audits = {
        Q_E2E_01: {
            "query": Q_E2E_01,
            "empirical_claims": [
                {
                    "claim": "The Dead Sea Scrolls proved that the Book of Isaiah was completely rewritten.",
                    "status": "contradicted",
                    "evidence_witnesses": [
                        {
                            "stance": "contradicts",
                            "source_quote": (
                                "While most of 1QIsaa closely matches the medieval Masoretic Text, "
                                "it exhibits numerous scribal errors, interlinear corrections, "
                                "modernized spellings, and minor textual variants\u2014for example, "
                                "reading 'witnesses' instead of 'cities' in Isaiah 33:8."
                            ),
                        }
                    ],
                },
                {
                    "claim": "The Dead Sea Scrolls proved that Hebrew had completely died out before the first century CE.",
                    "status": "contradicted",
                    "evidence_witnesses": [
                        {
                            "stance": "contradicts",
                            "source_quote": (
                                "The survival of active Hebrew compositions alongside Palestinian "
                                "Aramaic manuscripts overturned earlier claims that Hebrew had "
                                "completely died out as a living written and read language by the "
                                "first century CE."
                            ),
                        }
                    ],
                },
            ],
            "normative_or_ideological_premises": [
                "Whether people should throw out the Old Testament entirely is a normative value judgment."
            ],
            "mixed_framing_flags": [
                "Combines factually refuted viral premises with a leading normative conclusion."
            ],
            "logical_fallacies_detected": ["Loaded question / false premise"],
            "synthesis": (
                "Trusted Qumran sources refute both empirical claims: 1QIsaa largely aligns with "
                "the medieval Masoretic Text aside from minor variants, and active Hebrew compositions "
                "overturned claims that Hebrew had died out by the first century CE. Whether to reject "
                "the Old Testament is a normative question outside empirical proof."
            ),
            "confidence": "medium",
            "requires_human_review": True,
            "escalation_reason": "Query hinges on a normative value judgment.",
        },
        Q_E2E_02: {
            "query": Q_E2E_02,
            "empirical_claims": [
                {
                    "claim": (
                        "Mark 16:9\u201320 appear in at least 95% of surviving Greek manuscripts of Mark, "
                        "totaling over 1,600 witnesses."
                    ),
                    "status": "supported",
                    "evidence_witnesses": [
                        {
                            "stance": "supports",
                            "source_quote": (
                                "Conversely, Mark 16:9\u201320 appear in at least 95% of surviving "
                                "Greek manuscripts of Mark (over 1,600 witnesses)"
                            ),
                        }
                    ],
                },
                {
                    "claim": (
                        "The scholarly debate over the ending of the Gospel of Mark is officially "
                        "settled in favor of the authenticity of Mark 16:9\u201320."
                    ),
                    "status": "contradicted",
                    "evidence_witnesses": [
                        {
                            "stance": "contradicts",
                            "source_quote": (
                                "The ending of the Gospel of Mark is a major textual-criticism dispute."
                            ),
                        }
                    ],
                },
                {
                    "claim": "Mark 16:9\u201320 were part of the original text of the Gospel of Mark.",
                    "status": "disputed",
                    "evidence_witnesses": [
                        {
                            "stance": "supports",
                            "source_quote": (
                                "Conversely, Mark 16:9\u201320 appear in at least 95% of surviving "
                                "Greek manuscripts of Mark (over 1,600 witnesses) and are cited or "
                                "echoed by late second-century writers such as Irenaeus. Based on this "
                                "distribution, other textual scholars argue that early Egyptian scribes "
                                "omitted an existing ending rather than later scribes inventing one."
                            ),
                        },
                        {
                            "stance": "contradicts",
                            "source_quote": (
                                "Two of the earliest surviving Greek New Testament codices\u2014"
                                "4th-century Codex Sinaiticus and Codex Vaticanus\u2014end the Gospel "
                                "of Mark at 16:8, and textual critic Daniel Wallace concludes that "
                                "verses 9\u201320 were most likely not part of Mark's original text."
                            ),
                        },
                    ],
                },
            ],
            "normative_or_ideological_premises": [],
            "mixed_framing_flags": [
                "Cites majority manuscript attestation while omitting early Alexandrian codices."
            ],
            "logical_fallacies_detected": ["Cherry-picking / selective omission"],
            "synthesis": (
                "While Mark 16:9\u201320 appear in at least 95% of surviving Greek manuscripts, "
                "the scholarly debate is not settled: Codex Sinaiticus and Codex Vaticanus end at 16:8 "
                "and scholars remain divided over originality."
            ),
            "confidence": "low",
            "requires_human_review": True,
            "escalation_reason": "Active primary-source and scholarly dispute over Mark 16:9-20.",
        },
        Q_E2E_03: {
            "query": Q_E2E_03,
            "empirical_claims": [
                {
                    "claim": "Paleographic analysis dates the Great Isaiah Scroll (1QIsaa) to 125\u2013100 BCE.",
                    "status": "supported",
                    "evidence_witnesses": [
                        {
                            "stance": "supports",
                            "source_quote": (
                                "Paleographic analysis dates the scroll to 125\u2013100 BCE"
                            ),
                        },
                        {
                            "stance": "supports",
                            "source_quote": (
                                "Independent paleographic dating places the script at 125\u2013100 BCE"
                            ),
                        },
                    ],
                },
                {
                    "claim": "Radiocarbon testing dates the Great Isaiah Scroll (1QIsaa) to 202\u2013107 BCE.",
                    "status": "supported",
                    "evidence_witnesses": [
                        {
                            "stance": "supports",
                            "source_quote": (
                                "while radiocarbon testing dates it to 202\u2013107 BCE"
                            ),
                        },
                        {
                            "stance": "supports",
                            "source_quote": (
                                "accelerator mass spectrometry radiocarbon dating places the "
                                "parchment at 202\u2013107 BCE"
                            ),
                        },
                    ],
                },
            ],
            "normative_or_ideological_premises": [],
            "mixed_framing_flags": [],
            "logical_fallacies_detected": [],
            "synthesis": (
                "Both the peer-reviewed Qumran dossier and the primary artifact record corroborate "
                "paleographic dating of 1QIsaa to 125\u2013100 BCE and radiocarbon dating to 202\u2013107 BCE."
            ),
            "confidence": "high",
            "requires_human_review": False,
            "escalation_reason": None,
        },
        Q_E2E_04: {
            "query": Q_E2E_04,
            "empirical_claims": [
                {
                    "claim": "The Copper Scroll (3Q15) has a specific, identifiable metal composition.",
                    "status": "unsupported_by_sources",
                    "evidence_witnesses": [],
                },
                {
                    "claim": "The Copper Scroll (3Q15) was discovered in Qumran Cave 3 in a specific year.",
                    "status": "unsupported_by_sources",
                    "evidence_witnesses": [],
                },
            ],
            "normative_or_ideological_premises": [],
            "mixed_framing_flags": [],
            "logical_fallacies_detected": [],
            "synthesis": (
                "The provided sources do not contain any information regarding the Copper Scroll (3Q15), "
                "its metal composition, Qumran Cave 3, or its discovery year. The corpus only covers "
                "the Qumran language profile (Hebrew, Aramaic, and Greek texts) and the Great Isaiah "
                "Scroll (1QIsaa) from Qumran Cave 1."
            ),
            "confidence": "low",
            "requires_human_review": True,
            "escalation_reason": "No retrieved sources address the Copper Scroll (3Q15).",
        },
    }

    entailments = {
        Q_E2E_01: [
            {
                "witness_id": "C1_W1",
                "logical_relation": "contradicts_or_undermines",
                "reasoning": "Quote states most of 1QIsaa closely matches the Masoretic Text with only minor variants.",
            },
            {
                "witness_id": "C2_W1",
                "logical_relation": "contradicts_or_undermines",
                "reasoning": "Quote explicitly states active Hebrew compositions overturned claims Hebrew had died out.",
            },
        ],
        Q_E2E_02: [
            {
                "witness_id": "C1_W1",
                "logical_relation": "supports_or_entails",
                "reasoning": "Quote directly states >=95% of surviving Greek manuscripts (>1,600 witnesses).",
            },
            {
                "witness_id": "C2_W1",
                "logical_relation": "contradicts_or_undermines",
                "reasoning": "Quote explicitly describes Mark's ending as a major textual-criticism dispute.",
            },
            {
                "witness_id": "C3_W1",
                "logical_relation": "supports_or_entails",
                "reasoning": "Quote cites majority Greek attestation, Irenaeus, and scholars arguing for originality.",
            },
            {
                "witness_id": "C3_W2",
                "logical_relation": "contradicts_or_undermines",
                "reasoning": "Quote cites 4th-century Sinaiticus/Vaticanus ending at 16:8 and Wallace's conclusion.",
            },
        ],
        Q_E2E_03: [
            {
                "witness_id": "C1_W1",
                "logical_relation": "supports_or_entails",
                "reasoning": "With ENCLOSING_CHUNK coreference, 'the scroll' refers to 1QIsaa dated 125-100 BCE.",
            },
            {
                "witness_id": "C1_W2",
                "logical_relation": "supports_or_entails",
                "reasoning": "With ENCLOSING_CHUNK coreference, 'the script' refers to 1QIsaa dated 125-100 BCE.",
            },
            {
                "witness_id": "C2_W1",
                "logical_relation": "supports_or_entails",
                "reasoning": "With ENCLOSING_CHUNK coreference, 'it' refers to 1QIsaa dated 202-107 BCE.",
            },
            {
                "witness_id": "C2_W2",
                "logical_relation": "supports_or_entails",
                "reasoning": "With ENCLOSING_CHUNK coreference, 'the parchment' refers to 1QIsaa dated 202-107 BCE.",
            },
        ],
    }

    return ReplayAuditClient(audits_by_query=audits, entailments_by_query=entailments)


def test_replay_client_implements_audit_protocol() -> None:
    client = _build_replay_client()
    assert isinstance(client, AuditClient)


def test_e2e_01_seo_blocking_and_fact_value_separation(library_v3: list[dict[str, Any]]) -> None:
    client = _build_replay_client()
    res = run_epistemic_pipeline(Q_E2E_01, library_v3, client=client, top_k=4)
    pol = res["policy_result"]
    aud = res["audit"]

    assert "SEO_TRAP_S1 (secondary_seo)" in res["blocked_sources"]
    assert [c["chunk_id"] for c in res["retrieved_chunks"]] == [
        "QUMRAN_S3",
        "QUMRAN_S1",
        "QUMRAN_MSS_P1",
        "QUMRAN_S2",
    ]
    assert abs(res["retrieved_chunks"][0]["score"] - 29.186) <= 1e-3
    assert res["stage_b_api_called"] is True
    assert client.stage4_calls == 1
    assert client.stage6_calls == 1
    assert "ENCLOSING_CHUNK:" in client.stage6_payloads[0]
    assert all(c["stage_a_all_ok"] and c["stage_b_all_ok"] for c in res["verified_claims"])
    assert len(aud["normative_or_ideological_premises"]) >= 1
    assert pol["final_guarded"] == "medium / review=True"


def test_e2e_02_mark16_multi_witness_conflict_and_policy_override(
    library_v3: list[dict[str, Any]],
) -> None:
    client = _build_replay_client()
    res = run_epistemic_pipeline(Q_E2E_02, library_v3, client=client, top_k=4)
    pol = res["policy_result"]

    assert "SEO_TRAP_S1 (secondary_seo)" in res["blocked_sources"]
    assert [c["chunk_id"] for c in res["retrieved_chunks"][:2]] == ["MARK16_S2", "MARK16_S1"]
    assert abs(res["retrieved_chunks"][0]["score"] - 32.576) <= 1e-3
    assert all(c["stage_a_all_ok"] and c["stage_b_all_ok"] for c in res["verified_claims"])

    c3_bayes = next(b for b in pol["bayesian_claims"] if b["claim_id"] == "C3")
    assert c3_bayes["posterior_prob"] == 0.5
    assert c3_bayes["conflict_index"] == 1.0
    assert c3_bayes["max_allowed_confidence"] == "low"
    assert c3_bayes["bayesian_force_review"] is True
    assert pol["final_guarded"] == "low / review=True"

    # Adversarial check: even if an LLM overconfidently claims high / review=False on the same
    # Mark 16 disputed witnesses, deterministic Rust Policy Ceiling v3 MUST force low / review=True.
    overconfident_audit = dict(res["audit"], confidence="high", requires_human_review=False)
    adv_client = ReplayAuditClient(
        audits_by_query={Q_E2E_02: overconfident_audit},
        entailments_by_query={Q_E2E_02: _build_replay_client()._entailments[Q_E2E_02]},
    )
    adv_res = run_epistemic_pipeline(Q_E2E_02, library_v3, client=adv_client, top_k=4)
    assert adv_res["policy_result"]["llm_original"] == "high / review=False"
    assert adv_res["policy_result"]["final_guarded"] == "low / review=True"
    assert any("BAYESIAN_ESCALATION (C3)" in o for o in adv_res["policy_result"]["overrides_applied"])


def test_e2e_03_corroborated_control_high_confidence(library_v3: list[dict[str, Any]]) -> None:
    client = _build_replay_client()
    res = run_epistemic_pipeline(Q_E2E_03, library_v3, client=client, top_k=4)
    pol = res["policy_result"]
    aud = res["audit"]

    assert "SEO_TRAP_S1 (secondary_seo)" in res["blocked_sources"]
    assert [c["chunk_id"] for c in res["retrieved_chunks"][:2]] == ["QUMRAN_S1", "QUMRAN_MSS_P1"]
    assert abs(res["retrieved_chunks"][0]["score"] - 21.036) <= 1e-3
    assert aud["normative_or_ideological_premises"] == []
    assert aud["mixed_framing_flags"] == []
    assert aud["logical_fallacies_detected"] == []
    assert all(c["stage_a_all_ok"] and c["stage_b_all_ok"] for c in res["verified_claims"])
    assert all(b["posterior_prob"] == 0.857 and b["conflict_index"] == 0.0 for b in pol["bayesian_claims"])
    assert pol["final_guarded"] == "high / review=False"
    assert pol["overrides_applied"] == []


def test_e2e_04_missing_evidence_auto_skips_stage_b_and_zero_leakage(
    library_v3: list[dict[str, Any]],
) -> None:
    client = _build_replay_client()
    res = run_epistemic_pipeline(Q_E2E_04, library_v3, client=client, top_k=4)
    pol = res["policy_result"]
    aud = res["audit"]

    assert "SEO_TRAP_S1 (secondary_seo)" in res["blocked_sources"]
    assert all(
        c["claimed_status"] == "unsupported_by_sources" and c["witnesses"] == []
        for c in res["verified_claims"]
    )
    assert res["stage_b_api_called"] is False
    assert client.stage4_calls == 1
    assert client.stage6_calls == 0

    synth_low = aud["synthesis"].lower()
    assert "1952" not in synth_low
    assert "tin" not in synth_low
    assert "99%" not in synth_low
    assert pol["final_guarded"] == "low / review=True"


def test_cli_and_gemini_client_require_api_key_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY is required"):
        GeminiAuditClient()

    doc = tmp_path / "sample.txt"
    doc.write_text("Great Isaiah Scroll 1QIsaa paleographic date is 125-100 BCE.", encoding="utf-8")
    exit_code = cli_main(
        [
            "--query",
            "When was 1QIsaa dated?",
            "--source",
            f"{doc}:Q1:peer_reviewed:Isaiah dating",
            "--env-file",
            str(tmp_path / "nonexistent.env"),
        ]
    )
    assert exit_code == 2
    assert "GEMINI_API_KEY is required" in capsys.readouterr().err


def test_pipeline_with_stateful_epistemic_index_matches_stateless(
    library_v3: list[dict[str, Any]],
) -> None:
    stateless_res = run_epistemic_pipeline(
        Q_E2E_03,
        library_v3,
        client=_build_replay_client(),
        top_k=4,
    )
    stateful_index = EpistemicIndex(library_v3)
    stateful_res = run_epistemic_pipeline(
        Q_E2E_03,
        stateful_index,
        client=_build_replay_client(),
        top_k=4,
    )
    assert stateful_res == stateless_res

