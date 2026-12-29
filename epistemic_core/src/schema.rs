use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceTier {
    PrimaryManuscript,
    PrimaryText,
    PeerReviewed,
    HistoricalSecondary,
    SecondarySeo,
    #[serde(other)]
    Unknown,
}

impl SourceTier {
    pub fn reliability(self) -> f64 {
        match self {
            SourceTier::PrimaryManuscript | SourceTier::PrimaryText => 0.90,
            SourceTier::PeerReviewed => 0.80,
            SourceTier::HistoricalSecondary => 0.65,
            SourceTier::SecondarySeo | SourceTier::Unknown => 0.00,
        }
    }

    pub fn is_trusted_tier(self) -> bool {
        matches!(
            self,
            SourceTier::PrimaryManuscript
                | SourceTier::PrimaryText
                | SourceTier::PeerReviewed
                | SourceTier::HistoricalSecondary
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SourceTier::PrimaryManuscript => "primary_manuscript",
            SourceTier::PrimaryText => "primary_text",
            SourceTier::PeerReviewed => "peer_reviewed",
            SourceTier::HistoricalSecondary => "historical_secondary",
            SourceTier::SecondarySeo => "secondary_seo",
            SourceTier::Unknown => "unknown",
        }
    }

    pub fn from_tier_str(s: &str) -> Self {
        match s {
            "primary_manuscript" => SourceTier::PrimaryManuscript,
            "primary_text" => SourceTier::PrimaryText,
            "peer_reviewed" => SourceTier::PeerReviewed,
            "historical_secondary" => SourceTier::HistoricalSecondary,
            "secondary_seo" => SourceTier::SecondarySeo,
            _ => SourceTier::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stance {
    Supports,
    Contradicts,
}

impl Stance {
    pub fn as_str(self) -> &'static str {
        match self {
            Stance::Supports => "supports",
            Stance::Contradicts => "contradicts",
        }
    }
}

/// Ordered Low < Medium < High so policy ceilings use native Rust comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceLevel {
    Low,
    Medium,
    High,
}

impl ConfidenceLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            ConfidenceLevel::Low => "low",
            ConfidenceLevel::Medium => "medium",
            ConfidenceLevel::High => "high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimStatus {
    Supported,
    Contradicted,
    Disputed,
    UnsupportedBySources,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_title: String,
    pub source_tier: SourceTier,
    pub parent_context: String,
    pub section: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredChunk {
    #[serde(flatten)]
    pub chunk: Chunk,
    pub body_score: f64,
    pub parent_score: f64,
    pub bm25_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalOutput {
    pub top_results: Vec<ScoredChunk>,
    pub rejected_chunks: Vec<Chunk>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub chunk_id: String,
    pub source_tier: SourceTier,
    pub stance: Stance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesianResult {
    pub claim: String,
    pub posterior_prob: f64,
    pub support_strength: f64,
    pub contradict_strength: f64,
    pub conflict_index: f64,
    pub max_allowed_confidence: ConfidenceLevel,
    pub bayesian_force_review: bool,
    pub policy_reason: String,
    pub trusted_sources_used: Vec<String>,
}

// --- Stage A Input & Output Structs ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceWitnessInput {
    pub stance: Stance,
    pub source_quote: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalClaimInput {
    pub claim: String,
    pub status: ClaimStatus,
    pub evidence_witnesses: Vec<EvidenceWitnessInput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedWitness {
    pub witness_id: String,
    pub stance: Stance,
    pub source_quote: String,
    pub stage_a_verbatim_ok: bool,
    pub traced_chunk_id: Option<String>,
    pub traced_source_tier: Option<SourceTier>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedClaim {
    pub claim_id: String,
    pub claim: String,
    pub claimed_status: ClaimStatus,
    pub structural_errors: Vec<String>,
    pub stage_a_all_ok: bool,
    pub witnesses: Vec<TracedWitness>,
}

// --- Policy v3 Input & Output Structs ---

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedWitness {
    pub witness_id: String,
    pub stance: Stance,
    #[serde(default)]
    pub source_quote: Option<String>,
    pub traced_chunk_id: Option<String>,
    pub traced_source_tier: Option<SourceTier>,
    pub stage_a_verbatim_ok: bool,
    pub stage_b_aligned: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedClaim {
    pub claim_id: String,
    pub claim: String,
    pub claimed_status: ClaimStatus,
    #[serde(default)]
    pub structural_errors: Vec<String>,
    pub stage_a_all_ok: bool,
    pub stage_b_all_ok: bool,
    pub witnesses: Vec<VerifiedWitness>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditSummaryInput {
    pub confidence: ConfidenceLevel,
    pub requires_human_review: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimBayesianScore {
    pub claim_id: String,
    #[serde(flatten)]
    pub result: BayesianResult,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyResult {
    pub llm_original: String,
    pub final_guarded: String,
    pub final_confidence: ConfidenceLevel,
    pub final_requires_human_review: bool,
    pub overrides_applied: Vec<String>,
    pub bayesian_claims: Vec<ClaimBayesianScore>,
}
