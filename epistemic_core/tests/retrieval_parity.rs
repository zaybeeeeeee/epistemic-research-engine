use std::fs;
use serde::Deserialize;

use epistemic_core::bm25::{retrieve_bm25_v3, Bm25Index};
use epistemic_core::schema::Chunk;
use epistemic_core::tokenizer::tokenize_v2;

#[derive(Deserialize)]
struct ContractFixture {
    contract_version: String,
    float_tolerance: f64,
    bm25_fixture_corpus: Vec<Chunk>,
    tokenizer_vectors: Vec<TokenizerVector>,
    bm25_vectors: Vec<Bm25Vector>,
}

#[derive(Deserialize)]
struct TokenizerVector {
    id: String,
    input: String,
    expected_tokens: Vec<String>,
}

#[derive(Deserialize)]
struct ExpectedBm25Item {
    chunk_id: String,
    body_score: f64,
    parent_score: f64,
    bm25_score: f64,
}

#[derive(Deserialize)]
struct Bm25Vector {
    id: String,
    query: String,
    top_k: usize,
    parent_weight: f64,
    expected_rejected_ids: Vec<String>,
    expected_top_results: Vec<ExpectedBm25Item>,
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
fn tokenizer_matches_python_golden_vectors_v3() {
    let fixture = load_fixture();
    println!(
        "\n=== RUST TOKENIZER V2 PARITY CHECK ({} VECTORS) ===",
        fixture.tokenizer_vectors.len()
    );

    for v in &fixture.tokenizer_vectors {
        let got = tokenize_v2(&v.input);
        assert_eq!(got, v.expected_tokens, "{}: token mismatch", v.id);
        println!("  [PASS] {:10} | tokens={}", v.id, got.len());
    }
}

#[test]
fn bm25_v3_matches_python_golden_vectors_v3() {
    let fixture = load_fixture();
    let tol = fixture.float_tolerance;
    println!(
        "\n=== RUST FIELD-WEIGHTED BM25 V3 PARITY CHECK ({} VECTORS) ===",
        fixture.bm25_vectors.len()
    );

    for v in &fixture.bm25_vectors {
        let got = retrieve_bm25_v3(
            &v.query,
            &fixture.bm25_fixture_corpus,
            v.top_k,
            v.parent_weight,
        );

        let rejected_ids: Vec<String> = got
            .rejected_chunks
            .iter()
            .map(|c| c.chunk_id.clone())
            .collect();
        assert_eq!(
            rejected_ids, v.expected_rejected_ids,
            "{}: rejected chunks mismatch",
            v.id
        );
        assert_eq!(
            got.top_results.len(),
            v.expected_top_results.len(),
            "{}: top_k count mismatch",
            v.id
        );

        for (g, e) in got.top_results.iter().zip(v.expected_top_results.iter()) {
            assert_eq!(g.chunk.chunk_id, e.chunk_id, "{}: rank chunk_id mismatch", v.id);
            assert!(
                (g.body_score - e.body_score).abs() <= tol,
                "{}/{}: body_score mismatch (got={}, expected={})",
                v.id, g.chunk.chunk_id, g.body_score, e.body_score
            );
            assert!(
                (g.parent_score - e.parent_score).abs() <= tol,
                "{}/{}: parent_score mismatch (got={}, expected={})",
                v.id, g.chunk.chunk_id, g.parent_score, e.parent_score
            );
            assert!(
                (g.bm25_score - e.bm25_score).abs() <= tol,
                "{}/{}: bm25_score mismatch (got={}, expected={})",
                v.id, g.chunk.chunk_id, g.bm25_score, e.bm25_score
            );
        }

        let summary: Vec<String> = got
            .top_results
            .iter()
            .map(|r| format!("{}({:.3})", r.chunk.chunk_id, r.bm25_score))
            .collect();
        println!(
            "  [PASS] {:24} | blocked={:?} | top={:?}",
            v.id, rejected_ids, summary
        );
    }
}

#[test]
fn stateful_bm25_index_matches_stateless_golden_vectors_v3() {
    let fixture = load_fixture();
    let index = Bm25Index::build(&fixture.bm25_fixture_corpus);
    assert_eq!(index.len(), fixture.bm25_fixture_corpus.len());

    for v in &fixture.bm25_vectors {
        let stateless = retrieve_bm25_v3(
            &v.query,
            &fixture.bm25_fixture_corpus,
            v.top_k,
            v.parent_weight,
        );
        let stateful = index.query(&v.query, v.top_k, v.parent_weight);
        assert_eq!(
            stateful, stateless,
            "{}: stateful Bm25Index diverged from stateless retrieve_bm25_v3",
            v.id
        );
    }
}
