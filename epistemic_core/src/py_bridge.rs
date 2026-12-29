use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::bayesian::score_claim_bayesian;
use crate::bm25::{retrieve_bm25_v3, Bm25Index};
use crate::policy::enforce_pipeline_policy_v3;
use crate::schema::{
    AuditSummaryInput, Chunk, EmpiricalClaimInput, EvidenceItem, ScoredChunk, SourceTier,
    VerifiedClaim,
};
use crate::stage_a::{
    canonicalize_stage_a_text as rust_canonicalize_stage_a_text, stage_a_trace_claims_v3,
};
use crate::tokenizer::tokenize_v2 as rust_tokenize_v2;

fn parse_json<T: serde::de::DeserializeOwned>(raw: &str, label: &str) -> PyResult<T> {
    serde_json::from_str(raw)
        .map_err(|e| PyValueError::new_err(format!("Invalid JSON for {}: {}", label, e)))
}

fn to_json<T: serde::Serialize>(val: &T) -> PyResult<String> {
    serde_json::to_string(val)
        .map_err(|e| PyValueError::new_err(format!("JSON serialization failed: {}", e)))
}

fn extract_required_string(item: &Bound<'_, PyAny>, key: &str, idx: usize) -> PyResult<String> {
    let val = item.get_item(key).map_err(|_| {
        PyValueError::new_err(format!("Chunk at index {} is missing required key '{}'", idx, key))
    })?;
    val.extract::<String>().map_err(|e| {
        PyValueError::new_err(format!(
            "Chunk at index {} has invalid string for '{}': {}",
            idx, key, e
        ))
    })
}

fn extract_chunks_from_py(chunks: &Bound<'_, PyAny>) -> PyResult<Vec<Chunk>> {
    if let Ok(raw_json) = chunks.extract::<String>() {
        return parse_json(&raw_json, "chunks");
    }

    let iter = chunks.try_iter().map_err(|e| {
        PyValueError::new_err(format!(
            "Expected JSON string or iterable of chunk dicts for chunks: {}",
            e
        ))
    })?;

    let mut out = Vec::new();
    for (idx, elem_res) in iter.enumerate() {
        let item = elem_res?;
        let tier_str = extract_required_string(&item, "source_tier", idx)?;
        let parent_context = match item.get_item("parent_context") {
            Ok(v) if !v.is_none() => v.extract::<String>().map_err(|e| {
                PyValueError::new_err(format!(
                    "Chunk at index {} has invalid string for 'parent_context': {}",
                    idx, e
                ))
            })?,
            _ => String::new(),
        };

        out.push(Chunk {
            chunk_id: extract_required_string(&item, "chunk_id", idx)?,
            doc_id: extract_required_string(&item, "doc_id", idx)?,
            doc_title: extract_required_string(&item, "doc_title", idx)?,
            source_tier: SourceTier::from_tier_str(&tier_str),
            parent_context,
            section: extract_required_string(&item, "section", idx)?,
            text: extract_required_string(&item, "text", idx)?,
        });
    }
    Ok(out)
}

fn chunk_to_pydict<'py>(py: Python<'py>, ch: &Chunk) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("chunk_id", &ch.chunk_id)?;
    dict.set_item("doc_id", &ch.doc_id)?;
    dict.set_item("doc_title", &ch.doc_title)?;
    dict.set_item("source_tier", ch.source_tier.as_str())?;
    dict.set_item("parent_context", &ch.parent_context)?;
    dict.set_item("section", &ch.section)?;
    dict.set_item("text", &ch.text)?;
    Ok(dict)
}

fn scored_chunk_to_pydict<'py>(py: Python<'py>, sc: &ScoredChunk) -> PyResult<Bound<'py, PyDict>> {
    let dict = chunk_to_pydict(py, &sc.chunk)?;
    dict.set_item("body_score", sc.body_score)?;
    dict.set_item("parent_score", sc.parent_score)?;
    dict.set_item("bm25_score", sc.bm25_score)?;
    Ok(dict)
}

#[pyclass(frozen)]
pub struct EpistemicIndex {
    inner: Bm25Index,
}

#[pymethods]
impl EpistemicIndex {
    #[new]
    fn new(chunks: &Bound<'_, PyAny>) -> PyResult<Self> {
        let parsed = extract_chunks_from_py(chunks)?;
        Ok(Self {
            inner: Bm25Index::build(&parsed),
        })
    }

    #[staticmethod]
    fn from_json(chunks_json: &str) -> PyResult<Self> {
        let parsed: Vec<Chunk> = parse_json(chunks_json, "chunks")?;
        Ok(Self {
            inner: Bm25Index::build(&parsed),
        })
    }

    #[getter]
    fn trusted_count(&self) -> usize {
        self.inner.trusted_count()
    }

    #[getter]
    fn rejected_count(&self) -> usize {
        self.inner.rejected_count()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn rejected_chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut items = Vec::with_capacity(self.inner.rejected_count());
        for ch in self.inner.rejected_chunks() {
            items.push(chunk_to_pydict(py, ch)?);
        }
        PyList::new(py, items)
    }

    #[pyo3(signature = (query, top_k=4, parent_weight=0.30))]
    fn query_top_k<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        top_k: usize,
        parent_weight: f64,
    ) -> PyResult<Bound<'py, PyList>> {
        let scored = self.inner.query_top_k(query, top_k, parent_weight);
        let mut items = Vec::with_capacity(scored.len());
        for sc in &scored {
            items.push(scored_chunk_to_pydict(py, sc)?);
        }
        PyList::new(py, items)
    }

    #[pyo3(signature = (query, top_k=4, parent_weight=0.30))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        top_k: usize,
        parent_weight: f64,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let top = self.query_top_k(py, query, top_k, parent_weight)?;
        let rejected = self.rejected_chunks(py)?;
        Ok((top, rejected))
    }

    #[pyo3(signature = (query, top_k=4, parent_weight=0.30))]
    fn query_json(&self, query: &str, top_k: usize, parent_weight: f64) -> PyResult<String> {
        let out = self.inner.query(query, top_k, parent_weight);
        to_json(&out)
    }
}

#[pyfunction]
fn contract_version() -> &'static str {
    "3.0.0"
}

#[pyfunction]
fn tokenize_v2(text: &str) -> Vec<String> {
    rust_tokenize_v2(text)
}

#[pyfunction]
fn canonicalize_stage_a_text(text: &str) -> String {
    rust_canonicalize_stage_a_text(text)
}

#[pyfunction]
#[pyo3(signature = (query, chunks_json, top_k=4, parent_weight=0.30))]
fn retrieve_bm25_v3_json(
    query: &str,
    chunks_json: &str,
    top_k: usize,
    parent_weight: f64,
) -> PyResult<String> {
    let chunks: Vec<Chunk> = parse_json(chunks_json, "chunks")?;
    let out = retrieve_bm25_v3(query, &chunks, top_k, parent_weight);
    to_json(&out)
}

#[pyfunction]
fn stage_a_trace_claims_v3_json(claims_json: &str, chunks_json: &str) -> PyResult<String> {
    let claims: Vec<EmpiricalClaimInput> = parse_json(claims_json, "claims")?;
    let chunks: Vec<Chunk> = parse_json(chunks_json, "chunks")?;
    let out = stage_a_trace_claims_v3(&claims, &chunks);
    to_json(&out)
}

#[pyfunction]
#[pyo3(signature = (claim, evidence_json, prior=0.50, damping=0.50))]
fn score_claim_bayesian_json(
    claim: &str,
    evidence_json: &str,
    prior: f64,
    damping: f64,
) -> PyResult<String> {
    let items: Vec<EvidenceItem> = parse_json(evidence_json, "evidence_items")?;
    let out = score_claim_bayesian(claim, &items, prior, damping);
    to_json(&out)
}

#[pyfunction]
fn enforce_pipeline_policy_v3_json(
    audit_json: &str,
    verified_claims_json: &str,
) -> PyResult<String> {
    let audit: AuditSummaryInput = parse_json(audit_json, "audit")?;
    let claims: Vec<VerifiedClaim> = parse_json(verified_claims_json, "verified_claims")?;
    let out = enforce_pipeline_policy_v3(&audit, &claims);
    to_json(&out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EpistemicIndex>()?;
    m.add_function(wrap_pyfunction!(contract_version, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize_v2, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_stage_a_text, m)?)?;
    m.add_function(wrap_pyfunction!(retrieve_bm25_v3_json, m)?)?;
    m.add_function(wrap_pyfunction!(stage_a_trace_claims_v3_json, m)?)?;
    m.add_function(wrap_pyfunction!(score_claim_bayesian_json, m)?)?;
    m.add_function(wrap_pyfunction!(enforce_pipeline_policy_v3_json, m)?)?;
    Ok(())
}
