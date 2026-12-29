use std::fs;
use serde::Deserialize;

use epistemic_core::bayesian::score_claim_bayesian;
use epistemic_core::schema::{BayesianResult, EvidenceItem};

#[derive(Deserialize)]
struct ContractFixture {
    contract_version: String,
    float_tolerance: f64,
    bayesian_vectors: Vec<BayesianVector>,
}

#[derive(Deserialize)]
struct BayesianVector {
    id: String,
    claim: String,
    prior: f64,
    damping: f64,
    evidence_items: Vec<EvidenceItem>,
    expected: BayesianResult,
}

#[test]
fn bayesian_matches_python_golden_vectors_v3() {
    let raw = fs::read_to_string("tests/fixtures/rust_golden_vectors_v3.json")
        .expect("Failed to read rust_golden_vectors_v3.json");
    let fixture: ContractFixture =
        serde_json::from_str(&raw).expect("Failed to parse golden vectors JSON");

    assert_eq!(fixture.contract_version, "3.0.0");
    let tol = fixture.float_tolerance;

    println!("\n=== RUST BAYESIAN PARITY CHECK ({} VECTORS) ===", fixture.bayesian_vectors.len());
    for v in &fixture.bayesian_vectors {
        let got = score_claim_bayesian(&v.claim, &v.evidence_items, v.prior, v.damping);

        assert!(
            (got.posterior_prob - v.expected.posterior_prob).abs() <= tol,
            "{}: posterior_prob mismatch (got={}, expected={})",
            v.id, got.posterior_prob, v.expected.posterior_prob
        );
        assert!(
            (got.support_strength - v.expected.support_strength).abs() <= tol,
            "{}: support_strength mismatch (got={}, expected={})",
            v.id, got.support_strength, v.expected.support_strength
        );
        assert!(
            (got.contradict_strength - v.expected.contradict_strength).abs() <= tol,
            "{}: contradict_strength mismatch (got={}, expected={})",
            v.id, got.contradict_strength, v.expected.contradict_strength
        );
        assert!(
            (got.conflict_index - v.expected.conflict_index).abs() <= tol,
            "{}: conflict_index mismatch (got={}, expected={})",
            v.id, got.conflict_index, v.expected.conflict_index
        );
        assert_eq!(got.max_allowed_confidence, v.expected.max_allowed_confidence, "{}: cap mismatch", v.id);
        assert_eq!(got.bayesian_force_review, v.expected.bayesian_force_review, "{}: review mismatch", v.id);
        assert_eq!(got.trusted_sources_used, v.expected.trusted_sources_used, "{}: sources mismatch", v.id);
        assert_eq!(got.policy_reason, v.expected.policy_reason, "{}: reason mismatch", v.id);

        println!(
            "  [PASS] {:38} | post={:.3} | ci={:.3} | cap={:?} | review={}",
            v.id, got.posterior_prob, got.conflict_index, got.max_allowed_confidence, got.bayesian_force_review
        );
    }
}
