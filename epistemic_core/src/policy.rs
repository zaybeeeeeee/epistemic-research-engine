use crate::bayesian::score_claim_bayesian;
use crate::schema::{
    AuditSummaryInput, ClaimBayesianScore, ClaimStatus, ConfidenceLevel, EvidenceItem,
    PolicyResult, VerifiedClaim,
};

fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

fn py_float_str(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{:.1}", v)
    } else {
        format!("{}", v)
    }
}

pub fn enforce_pipeline_policy_v3(
    audit: &AuditSummaryInput,
    verified_claims: &[VerifiedClaim],
) -> PolicyResult {
    let mut final_conf = audit.confidence;
    let mut final_review = audit.requires_human_review;
    let mut overrides: Vec<String> = Vec::new();
    let mut bayesian_ledger: Vec<ClaimBayesianScore> = Vec::new();

    // 1. Citation verification gate (Stage A & Stage B)
    let failed_claims: Vec<&str> = verified_claims
        .iter()
        .filter(|c| !c.stage_a_all_ok || !c.stage_b_all_ok)
        .map(|c| c.claim_id.as_str())
        .collect();

    if !failed_claims.is_empty() {
        let formatted_ids = failed_claims
            .iter()
            .map(|id| format!("'{}'", id))
            .collect::<Vec<_>>()
            .join(", ");
        overrides.push(format!(
            "CITATION_VERIFICATION_FAILED ([{}]): capped 'low' + forced review",
            formatted_ids
        ));
        final_conf = ConfidenceLevel::Low;
        final_review = true;
    }

    // 2. Multi-witness Bayesian scoring per claim
    let mut unsupported_count = 0usize;
    let mut verified_claim_count = 0usize;

    for c in verified_claims {
        if c.claimed_status == ClaimStatus::UnsupportedBySources {
            unsupported_count += 1;
            continue;
        }

        let surviving_witnesses: Vec<EvidenceItem> = c
            .witnesses
            .iter()
            .filter(|w| w.stage_a_verbatim_ok && w.stage_b_aligned)
            .filter_map(|w| {
                let chunk_id = w.traced_chunk_id.clone()?;
                let source_tier = w.traced_source_tier?;
                Some(EvidenceItem {
                    chunk_id,
                    source_tier,
                    stance: w.stance,
                })
            })
            .collect();

        if surviving_witnesses.is_empty() {
            continue;
        }

        verified_claim_count += 1;
        let b_score = score_claim_bayesian(&c.claim, &surviving_witnesses, 0.50, 0.50);

        if final_conf > b_score.max_allowed_confidence {
            overrides.push(format!(
                "BAYESIAN_CAP ({}): '{}' -> '{}' ({})",
                c.claim_id,
                final_conf.as_str(),
                b_score.max_allowed_confidence.as_str(),
                b_score.policy_reason
            ));
            final_conf = b_score.max_allowed_confidence;
        }

        if b_score.bayesian_force_review && !final_review {
            overrides.push(format!(
                "BAYESIAN_ESCALATION ({}): forced review (conflict_index={})",
                c.claim_id,
                py_float_str(b_score.conflict_index)
            ));
            final_review = true;
        }

        bayesian_ledger.push(ClaimBayesianScore {
            claim_id: c.claim_id.clone(),
            result: b_score,
        });
    }

    // 3. Unsupported gaps & calibration invariants
    if unsupported_count > 0 && verified_claim_count == 0 {
        if final_conf != ConfidenceLevel::Low {
            overrides.push(format!(
                "NO_VERIFIED_CLAIMS_CAP: '{}' -> 'low'",
                final_conf.as_str()
            ));
            final_conf = ConfidenceLevel::Low;
        }
        final_review = true;
    } else if unsupported_count > 0 && final_conf > ConfidenceLevel::Medium {
        overrides.push(format!(
            "UNSUPPORTED_GAP_CAP: '{}' -> 'medium'",
            final_conf.as_str()
        ));
        final_conf = ConfidenceLevel::Medium;
        final_review = true;
    }

    if final_review && final_conf == ConfidenceLevel::High {
        overrides.push(
            "CALIBRATION_INVARIANT: cannot hold 'high' while requires_human_review=True -> capped 'medium'"
                .to_string(),
        );
        final_conf = ConfidenceLevel::Medium;
    }

    PolicyResult {
        llm_original: format!(
            "{} / review={}",
            audit.confidence.as_str(),
            py_bool(audit.requires_human_review)
        ),
        final_guarded: format!("{} / review={}", final_conf.as_str(), py_bool(final_review)),
        final_confidence: final_conf,
        final_requires_human_review: final_review,
        overrides_applied: overrides,
        bayesian_claims: bayesian_ledger,
    }
}
