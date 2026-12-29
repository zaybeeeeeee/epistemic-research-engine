use std::collections::HashSet;

use crate::schema::{BayesianResult, ConfidenceLevel, EvidenceItem, SourceTier, Stance};

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

pub fn evidence_log_strength(source_tier: SourceTier, damping: f64) -> f64 {
    let r = source_tier.reliability();
    if r <= 0.50 {
        return 0.0;
    }
    (r / (1.0 - r)).powf(damping).ln()
}

pub fn score_claim_bayesian(
    claim: &str,
    evidence_items: &[EvidenceItem],
    prior: f64,
    damping: f64,
) -> BayesianResult {
    let mut log_odds = (prior / (1.0 - prior)).ln();
    let mut support_strength = 0.0_f64;
    let mut contradict_strength = 0.0_f64;
    let mut used_sources: Vec<String> = Vec::new();
    let mut seen_chunk_stances: HashSet<(String, Stance)> = HashSet::new();

    for item in evidence_items {
        // Guardrail: one chunk with the same stance cannot self-corroborate
        if !seen_chunk_stances.insert((item.chunk_id.clone(), item.stance)) {
            continue;
        }

        let weight = evidence_log_strength(item.source_tier, damping);
        if weight == 0.0 {
            continue;
        }

        used_sources.push(format!(
            "{} ({}: {})",
            item.chunk_id,
            item.source_tier.as_str(),
            item.stance.as_str()
        ));

        match item.stance {
            Stance::Supports => {
                log_odds += weight;
                support_strength += weight;
            }
            Stance::Contradicts => {
                log_odds -= weight;
                contradict_strength += weight;
            }
        }
    }

    let posterior_odds = log_odds.exp();
    let posterior_prob = posterior_odds / (1.0 + posterior_odds);

    let max_side = support_strength.max(contradict_strength);
    let min_side = support_strength.min(contradict_strength);
    let conflict_index = if max_side > 0.0 {
        min_side / max_side
    } else {
        0.0
    };

    let (max_allowed_confidence, bayesian_force_review, policy_reason) = if used_sources.is_empty()
    {
        (
            ConfidenceLevel::Low,
            true,
            "No verified trusted evidence.".to_string(),
        )
    } else if conflict_index >= 0.40 {
        (
            ConfidenceLevel::Low,
            true,
            format!(
                "Primary-source conflict detected (conflict_index={:.2} >= 0.40).",
                conflict_index
            ),
        )
    } else if max_side < 1.2 {
        (
            ConfidenceLevel::Medium,
            false,
            "Single moderate-tier source only; independent corroboration recommended.".to_string(),
        )
    } else {
        (
            ConfidenceLevel::High,
            false,
            "Strong corroborated consensus across trusted sources with zero material conflict."
                .to_string(),
        )
    };

    BayesianResult {
        claim: claim.to_string(),
        posterior_prob: round3(posterior_prob),
        support_strength: round3(support_strength),
        contradict_strength: round3(contradict_strength),
        conflict_index: round3(conflict_index),
        max_allowed_confidence,
        bayesian_force_review,
        policy_reason,
        trusted_sources_used: used_sources,
    }
}
