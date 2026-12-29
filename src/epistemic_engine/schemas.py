"""Pydantic v2 schemas matching Contract v3.0.0 and Pipeline v3.1."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SourceTier = Literal[
    "primary_manuscript",
    "primary_text",
    "peer_reviewed",
    "historical_secondary",
    "secondary_seo",
    "unknown",
]
Stance = Literal["supports", "contradicts"]
ClaimStatus = Literal["supported", "contradicted", "disputed", "unsupported_by_sources"]
ConfidenceLevel = Literal["high", "medium", "low"]
LogicalRelation = Literal[
    "supports_or_entails",
    "contradicts_or_undermines",
    "misrepresented_or_insufficient",
]


class EvidenceWitness(BaseModel):
    stance: Stance = Field(
        description=(
            "'supports' if this quote corroborates or provides evidential support for the claim; "
            "'contradicts' if it refutes or provides countervailing evidence against it."
        )
    )
    source_quote: str = Field(
        description="Exact, unaltered verbatim substring copied directly from one provided source chunk."
    )


class EmpiricalClaimV3(BaseModel):
    claim: str = Field(
        description=(
            "A single falsifiable factual, historical, linguistic, or scientific statement. "
            "Do NOT include pure normative 'ought' or moral-obligation claims here."
        )
    )
    status: ClaimStatus = Field(
        description=(
            "'supported' when trusted quotes corroborate the claim without conflict; "
            "'contradicted' when trusted quotes refute it without conflict; "
            "'disputed' when provided sources contain BOTH supporting and contradicting evidence on the claim; "
            "'unsupported_by_sources' when no provided source addresses the claim."
        )
    )
    evidence_witnesses: list[EvidenceWitness] = Field(
        description=(
            "List of ALL distinct corroborating and/or contradicting verbatim quotes across the provided sources. "
            "Include one entry per distinct source chunk that addresses the claim. "
            "MUST be an empty list [] if status is 'unsupported_by_sources'."
        )
    )


class EpistemicAuditV3(BaseModel):
    query: str
    empirical_claims: list[EmpiricalClaimV3]
    normative_or_ideological_premises: list[str] = Field(
        description=(
            "Underlying moral obligations ('should'/'ought'), subjective value judgments, "
            "or metaphysical assumptions. Empty [] on clean factual queries."
        )
    )
    mixed_framing_flags: list[str] = Field(
        description=(
            "Real facts used selectively, leading framing, or fact-value conflation. "
            "Empty [] on clean factual queries."
        )
    )
    logical_fallacies_detected: list[str]
    synthesis: str
    confidence: ConfidenceLevel = Field(
        description=(
            "Measures SOURCE COVERAGE & CONSENSUS—NOT certainty in your audit. "
            "'high' ONLY when all empirical claims are unanimously supported/contradicted, corroborated, "
            "AND requires_human_review is false. "
            "'medium' when sources resolve some claims but leave gaps or normative review triggers. "
            "'low' when core claims are unsupported_by_sources OR disputed across conflicting sources."
        )
    )
    requires_human_review: bool = Field(
        description=(
            "Set true whenever any claim is disputed across conflicting sources, "
            "key evidence is missing, or the query hinges on a value judgment."
        )
    )
    escalation_reason: Optional[str] = Field(default=None)


class WitnessEntailmentItem(BaseModel):
    witness_id: str
    logical_relation: LogicalRelation = Field(
        description=(
            "'supports_or_entails' if the quote directly states the claim OR provides genuine cited "
            "primary/scholarly evidence supporting it without adding unstated entities or altering dates/methods. "
            "'contradicts_or_undermines' if the quote directly refutes the claim OR cites countervailing "
            "primary/scholarly evidence against it. "
            "'misrepresented_or_insufficient' if the quote is unrelated, omits essential factual assertions, "
            "adds unstated groups/dates, or distorts meaning."
        )
    )
    reasoning: str = Field(
        description="One concise diagnostic sentence explaining the logical alignment or gap."
    )


class BatchWitnessEntailmentAudit(BaseModel):
    verdicts: list[WitnessEntailmentItem]
