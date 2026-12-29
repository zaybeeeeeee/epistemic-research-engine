use std::collections::{HashMap, HashSet};

use crate::schema::{Chunk, RetrievalOutput, ScoredChunk};
use crate::tokenizer::tokenize_v2;

const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

pub fn bm25_field_scores(
    query_tokens: &[String],
    field_docs: &[Vec<String>],
    k1: f64,
    b: f64,
) -> Vec<f64> {
    let n_docs = field_docs.len();
    if n_docs == 0 {
        return Vec::new();
    }

    let total_len: usize = field_docs.iter().map(|d| d.len()).sum();
    let avg_len = if total_len > 0 {
        total_len as f64 / n_docs as f64
    } else {
        1.0
    };

    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for tokens in field_docs {
        let unique: HashSet<&str> = tokens.iter().map(|s| s.as_str()).collect();
        for token in unique {
            *doc_freq.entry(token).or_insert(0) += 1;
        }
    }

    let mut scores = Vec::with_capacity(n_docs);
    for tokens in field_docs {
        let mut tf_counts: HashMap<&str, usize> = HashMap::new();
        for t in tokens {
            *tf_counts.entry(t.as_str()).or_insert(0) += 1;
        }

        let doc_len = tokens.len() as f64;
        let mut score = 0.0_f64;

        for term in query_tokens {
            let Some(&tf_raw) = tf_counts.get(term.as_str()) else {
                continue;
            };
            let df = *doc_freq.get(term.as_str()).unwrap_or(&0) as f64;
            let idf = ((n_docs as f64 - df + 0.5) / (df + 0.5) + 1.0).ln();
            let tf = tf_raw as f64;
            let phrase_boost = if term.contains('_') { 1.5 } else { 1.0 };

            score += phrase_boost
                * idf
                * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / avg_len))));
        }

        scores.push(score);
    }

    scores
}

pub fn retrieve_bm25_v3(
    query: &str,
    chunks: &[Chunk],
    top_k: usize,
    parent_weight: f64,
) -> RetrievalOutput {
    let mut trusted: Vec<Chunk> = Vec::new();
    let mut rejected: Vec<Chunk> = Vec::new();

    for ch in chunks {
        if ch.source_tier.is_trusted_tier() {
            trusted.push(ch.clone());
        } else {
            rejected.push(ch.clone());
        }
    }

    let query_tokens = tokenize_v2(query);
    let body_docs: Vec<Vec<String>> = trusted
        .iter()
        .map(|c| tokenize_v2(&format!("{} {}", c.section, c.text)))
        .collect();
    let parent_docs: Vec<Vec<String>> = trusted
        .iter()
        .map(|c| tokenize_v2(&c.parent_context))
        .collect();

    let body_scores = bm25_field_scores(&query_tokens, &body_docs, BM25_K1, BM25_B);
    let parent_scores = bm25_field_scores(&query_tokens, &parent_docs, BM25_K1, BM25_B);

    let mut scored: Vec<ScoredChunk> = trusted
        .into_iter()
        .zip(body_scores.into_iter().zip(parent_scores))
        .map(|(chunk, (b_score, p_score))| {
            let weighted_parent = parent_weight * p_score;
            let total = b_score + weighted_parent;
            ScoredChunk {
                chunk,
                body_score: round3(b_score),
                parent_score: round3(weighted_parent),
                bm25_score: round3(total),
            }
        })
        .collect();

    scored.sort_by(|a, b| b.bm25_score.total_cmp(&a.bm25_score));
    scored.truncate(top_k);

    RetrievalOutput {
        top_results: scored,
        rejected_chunks: rejected,
    }
}

/// Precomputed single-field inverted BM25 postings table.
#[derive(Debug, Clone)]
struct FieldIndex {
    n_docs: usize,
    postings: HashMap<String, Vec<(usize, f64)>>,
}

impl FieldIndex {
    fn build(field_docs: &[Vec<String>], k1: f64, b: f64) -> Self {
        let n_docs = field_docs.len();
        if n_docs == 0 {
            return Self {
                n_docs: 0,
                postings: HashMap::new(),
            };
        }

        let total_len: usize = field_docs.iter().map(|d| d.len()).sum();
        let avg_len = if total_len > 0 {
            total_len as f64 / n_docs as f64
        } else {
            1.0
        };

        let mut per_doc_tfs: Vec<(f64, HashMap<&str, usize>)> = Vec::with_capacity(n_docs);
        let mut doc_freq: HashMap<&str, usize> = HashMap::new();

        for tokens in field_docs {
            let mut tf_counts: HashMap<&str, usize> = HashMap::new();
            for token in tokens {
                *tf_counts.entry(token.as_str()).or_insert(0) += 1;
            }
            for &unique_term in tf_counts.keys() {
                *doc_freq.entry(unique_term).or_insert(0) += 1;
            }
            per_doc_tfs.push((tokens.len() as f64, tf_counts));
        }

        let mut postings: HashMap<String, Vec<(usize, f64)>> =
            HashMap::with_capacity(doc_freq.len());

        for (doc_idx, (doc_len, tf_counts)) in per_doc_tfs.into_iter().enumerate() {
            let length_norm = k1 * (1.0 - b + b * (doc_len / avg_len));
            for (term, tf_raw) in tf_counts {
                let df = *doc_freq.get(term).unwrap_or(&0) as f64;
                let idf = ((n_docs as f64 - df + 0.5) / (df + 0.5) + 1.0).ln();
                let tf = tf_raw as f64;
                let phrase_boost = if term.contains('_') { 1.5 } else { 1.0 };
                let contrib = phrase_boost * idf * ((tf * (k1 + 1.0)) / (tf + length_norm));

                postings
                    .entry(term.to_string())
                    .or_default()
                    .push((doc_idx, contrib));
            }
        }

        Self { n_docs, postings }
    }

    fn score(&self, query_tokens: &[String]) -> Vec<f64> {
        let mut scores = vec![0.0_f64; self.n_docs];
        for term in query_tokens {
            if let Some(entries) = self.postings.get(term.as_str()) {
                for &(doc_idx, contrib) in entries {
                    scores[doc_idx] += contrib;
                }
            }
        }
        scores
    }
}

/// Persistent stateful BM25 v3 index with Primary-Source Gate and precomputed IDF postings.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    trusted_chunks: Vec<Chunk>,
    rejected_chunks: Vec<Chunk>,
    body_index: FieldIndex,
    parent_index: FieldIndex,
}

impl Bm25Index {
    pub fn build(chunks: &[Chunk]) -> Self {
        let mut trusted_chunks: Vec<Chunk> = Vec::new();
        let mut rejected_chunks: Vec<Chunk> = Vec::new();

        for ch in chunks {
            if ch.source_tier.is_trusted_tier() {
                trusted_chunks.push(ch.clone());
            } else {
                rejected_chunks.push(ch.clone());
            }
        }

        let body_docs: Vec<Vec<String>> = trusted_chunks
            .iter()
            .map(|c| tokenize_v2(&format!("{} {}", c.section, c.text)))
            .collect();
        let parent_docs: Vec<Vec<String>> = trusted_chunks
            .iter()
            .map(|c| tokenize_v2(&c.parent_context))
            .collect();

        let body_index = FieldIndex::build(&body_docs, BM25_K1, BM25_B);
        let parent_index = FieldIndex::build(&parent_docs, BM25_K1, BM25_B);

        Self {
            trusted_chunks,
            rejected_chunks,
            body_index,
            parent_index,
        }
    }

    pub fn len(&self) -> usize {
        self.trusted_chunks.len() + self.rejected_chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn trusted_count(&self) -> usize {
        self.trusted_chunks.len()
    }

    pub fn rejected_count(&self) -> usize {
        self.rejected_chunks.len()
    }

    pub fn rejected_chunks(&self) -> &[Chunk] {
        &self.rejected_chunks
    }

    pub fn query_top_k(&self, query: &str, top_k: usize, parent_weight: f64) -> Vec<ScoredChunk> {
        if top_k == 0 || self.trusted_chunks.is_empty() {
            return Vec::new();
        }

        let query_tokens = tokenize_v2(query);
        let body_scores = self.body_index.score(&query_tokens);
        let parent_scores = self.parent_index.score(&query_tokens);

        let mut ranked: Vec<(usize, f64, f64, f64)> = body_scores
            .into_iter()
            .zip(parent_scores)
            .enumerate()
            .map(|(idx, (b_score, p_score))| {
                let weighted_parent = parent_weight * p_score;
                let total = b_score + weighted_parent;
                (idx, round3(b_score), round3(weighted_parent), round3(total))
            })
            .collect();

        ranked.sort_by(|a, b| b.3.total_cmp(&a.3));
        ranked.truncate(top_k);

        ranked
            .into_iter()
            .map(|(idx, body_score, parent_score, bm25_score)| ScoredChunk {
                chunk: self.trusted_chunks[idx].clone(),
                body_score,
                parent_score,
                bm25_score,
            })
            .collect()
    }

    pub fn query(&self, query: &str, top_k: usize, parent_weight: f64) -> RetrievalOutput {
        RetrievalOutput {
            top_results: self.query_top_k(query, top_k, parent_weight),
            rejected_chunks: self.rejected_chunks.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::SourceTier;

    fn sample_chunks() -> Vec<Chunk> {
        vec![
            Chunk {
                chunk_id: "C1".to_string(),
                doc_id: "D1".to_string(),
                doc_title: "Doc One".to_string(),
                source_tier: SourceTier::PeerReviewed,
                parent_context: "Isaiah scroll Qumran dating".to_string(),
                section: "Dating".to_string(),
                text: "Paleographic dating places 1QIsaa at 125-100 BCE.".to_string(),
            },
            Chunk {
                chunk_id: "C2".to_string(),
                doc_id: "D2".to_string(),
                doc_title: "Doc Two".to_string(),
                source_tier: SourceTier::PrimaryManuscript,
                parent_context: "Mark 16 Codex Sinaiticus".to_string(),
                section: "Codices".to_string(),
                text: "Codex Sinaiticus ends the Gospel of Mark at 16:8.".to_string(),
            },
            Chunk {
                chunk_id: "SEO1".to_string(),
                doc_id: "SEO".to_string(),
                doc_title: "Blog".to_string(),
                source_tier: SourceTier::SecondarySeo,
                parent_context: "Isaiah Mark viral secrets".to_string(),
                section: "Clickbait".to_string(),
                text: "Shocking secrets about Isaiah and Mark.".to_string(),
            },
        ]
    }

    #[test]
    fn stateful_index_handles_empty_and_all_untrusted_corpora() {
        let empty = Bm25Index::build(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.trusted_count(), 0);
        assert_eq!(empty.rejected_count(), 0);
        assert_eq!(empty.query("isaiah", 4, 0.30), retrieve_bm25_v3("isaiah", &[], 4, 0.30));

        let seo_only = vec![sample_chunks().pop().unwrap()];
        let idx = Bm25Index::build(&seo_only);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.trusted_count(), 0);
        assert_eq!(idx.rejected_count(), 1);
        assert_eq!(
            idx.query("isaiah secrets", 4, 0.30),
            retrieve_bm25_v3("isaiah secrets", &seo_only, 4, 0.30)
        );
    }

    #[test]
    fn stateful_index_matches_stateless_on_repeated_terms_and_edge_params() {
        let chunks = sample_chunks();
        let idx = Bm25Index::build(&chunks);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.trusted_count(), 2);
        assert_eq!(idx.rejected_count(), 1);

        for (query, top_k, pw) in [
            ("isaiah isaiah paleographic dating", 4, 0.30),
            ("mark codex sinaiticus", 0, 0.30),
            ("mark codex sinaiticus", 50, 0.0),
            ("qumran scroll", 2, 0.85),
            ("unmatched xyzzy query", 2, 0.30),
        ] {
            assert_eq!(
                idx.query(query, top_k, pw),
                retrieve_bm25_v3(query, &chunks, top_k, pw),
                "mismatch for query={query:?}, top_k={top_k}, pw={pw}"
            );
        }
    }
}
