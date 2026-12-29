use std::fs;
use serde::Deserialize;

use epistemic_core::policy::enforce_pipeline_policy_v3;
use epistemic_core::schema::{
    AuditSummaryInput, Chunk, EmpiricalClaimInput, PolicyResult, TracedClaim, VerifiedClaim,
};
use epistemic_core::stage_a::stage_a_trace_claims_v3;

#[derive(Deserialize)]
struct ContractFixture {
    contract_version: String,
    float_tolerance: f64,
    bm25_fixture_corpus: Vec<Chunk>,
    stage_a_vectors: Vec<StageAVector>,
    policy_vectors: Vec<PolicyVector>,
}

#[derive(Deserialize)]
struct StageAVector {
    id: String,
    #[serde(default)]
    custom_corpus: Option<Vec<Chunk>>,
    input_claims: Vec<EmpiricalClaimInput>,
    expected_traced: Vec<TracedClaim>,
}

#[derive(Deserialize)]
struct PolicyVector {
    id: String,
    audit_input: AuditSummaryInput,
    verified_claims_input: Vec<VerifiedClaim>,
    expected: PolicyResult,
}

fn load_fixture() -> ContractFixture {
    let raw = fs::read_to_string("tests/fixtures/rust_golden_vectors_v3.json")
        .expect("Failed to read rust_golden_vectors_v3.json");
    let fixture: ContractFixture =
        serde_json::from_str(&raw).expect("Failed to parse golden vectors JSON");
    assert_eq!(fixture.contract_version, "3.0.0");
    fixture
}

#[test]
fn stage_a_matches_python_golden_vectors_v3() {
    let fixture = load_fixture();
    println!(
        "\n=== RUST STAGE A PARITY CHECK ({} VECTORS) ===",
        fixture.stage_a_vectors.len()
    );

    for v in &fixture.stage_a_vectors {
        let chunks = v
            .custom_corpus
            .as_deref()
            .unwrap_or(&fixture.bm25_fixture_corpus);
        let got = stage_a_trace_claims_v3(&v.input_claims, chunks);
        assert_eq!(got, v.expected_traced, "{}: Stage A trace mismatch", v.id);

        let c0 = &got[0];
        println!(
            "  [PASS] {:38} | A_ok={:<5} | witnesses={} | errors={:?}",
            v.id,
            c0.stage_a_all_ok,
            c0.witnesses.len(),
            c0.structural_errors
        );
    }
}

#[test]
fn policy_matches_python_golden_vectors_v3() {
    let fixture = load_fixture();
    let tol = fixture.float_tolerance;
    println!(
        "\n=== RUST POLICY V3 PARITY CHECK ({} VECTORS) ===",
        fixture.policy_vectors.len()
    );

    for v in &fixture.policy_vectors {
        let got = enforce_pipeline_policy_v3(&v.audit_input, &v.verified_claims_input);

        assert_eq!(got.llm_original, v.expected.llm_original, "{}: llm_original mismatch", v.id);
        assert_eq!(got.final_guarded, v.expected.final_guarded, "{}: final_guarded mismatch", v.id);
        assert_eq!(got.final_confidence, v.expected.final_confidence, "{}: final_confidence mismatch", v.id);
        assert_eq!(
            got.final_requires_human_review,
            v.expected.final_requires_human_review,
            "{}: review mismatch",
            v.id
        );
        assert_eq!(
            got.overrides_applied, v.expected.overrides_applied,
            "{}: overrides mismatch",
            v.id
        );
        assert_eq!(
            got.bayesian_claims.len(),
            v.expected.bayesian_claims.len(),
            "{}: bayesian ledger length mismatch",
            v.id
        );

        for (g, e) in got.bayesian_claims.iter().zip(v.expected.bayesian_claims.iter()) {
            assert_eq!(g.claim_id, e.claim_id, "{}: claim_id mismatch", v.id);
            assert!((g.result.posterior_prob - e.result.posterior_prob).abs() <= tol);
            assert!((g.result.conflict_index - e.result.conflict_index).abs() <= tol);
            assert_eq!(g.result.max_allowed_confidence, e.result.max_allowed_confidence);
            assert_eq!(g.result.bayesian_force_review, e.result.bayesian_force_review);
        }

        println!(
            "  [PASS] {:48} | {} -> {} | overrides={}",
            v.id,
            got.llm_original,
            got.final_guarded,
            got.overrides_applied.len()
        );
    }
}
