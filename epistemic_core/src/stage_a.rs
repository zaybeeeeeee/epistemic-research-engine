use crate::schema::{Chunk, ClaimStatus, EmpiricalClaimInput, TracedClaim, TracedWitness};

/// Normalizes typographic and PDF-extraction formatting noise without relaxing
/// any word, letter, or digit comparisons:
/// - Strips invisible soft hyphens and zero-width markers (`\u{00AD}`, `\u{200B}`, `\u{FEFF}`).
/// - Expands common PDF Latin ligatures (`ﬀ`, `ﬁ`, `ﬂ`, `ﬃ`, `ﬄ`).
/// - Normalizes curly/typographic quotes to ASCII `"` and `'`.
/// - Normalizes en-dashes, em-dashes, and Unicode hyphens/minus signs to ASCII `-`.
/// - Rejoins soft line-wrap hyphens (`"paleo-\n  graphic"` -> `"paleographic"`) and
///   wrapped numeric ranges (`"202-\n  107"` -> `"202-107"`).
/// - Collapses all remaining whitespace/newline runs into single ASCII spaces and trims ends.
pub fn canonicalize_stage_a_text(text: &str) -> String {
    let mut mapped: Vec<char> = Vec::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                mapped.push('\n');
            }
            '\n' => mapped.push('\n'),
            '\u{00AD}' | '\u{200B}' | '\u{FEFF}' => {}
            '\u{FB00}' => {
                mapped.push('f');
                mapped.push('f');
            }
            '\u{FB01}' => {
                mapped.push('f');
                mapped.push('i');
            }
            '\u{FB02}' => {
                mapped.push('f');
                mapped.push('l');
            }
            '\u{FB03}' => {
                mapped.push('f');
                mapped.push('f');
                mapped.push('i');
            }
            '\u{FB04}' => {
                mapped.push('f');
                mapped.push('f');
                mapped.push('l');
            }
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{00AB}' | '\u{00BB}' => mapped.push('"'),
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{02BC}' | '`' => mapped.push('\''),
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
            | '\u{2212}' => mapped.push('-'),
            c if c.is_whitespace() => mapped.push(' '),
            c => mapped.push(c),
        }
    }

    let mut out = String::with_capacity(mapped.len());
    let mut pending_space = false;
    let mut i = 0;

    while i < mapped.len() {
        if mapped[i] == '-' && !pending_space {
            let prev = out.chars().next_back();
            let mut j = i + 1;
            while j < mapped.len() && mapped[j] == ' ' {
                j += 1;
            }
            if j < mapped.len() && mapped[j] == '\n' {
                while j < mapped.len() && (mapped[j] == ' ' || mapped[j] == '\n') {
                    j += 1;
                }
                if prev.is_some_and(|p| p.is_alphabetic())
                    && mapped.get(j).is_some_and(|n| n.is_lowercase())
                {
                    i = j;
                    continue;
                } else if prev.is_some_and(|p| p.is_ascii_digit())
                    && mapped.get(j).is_some_and(|n| n.is_ascii_digit())
                {
                    out.push('-');
                    i = j;
                    continue;
                }
            }
        }

        let ch = mapped[i];
        if ch == ' ' || ch == '\n' {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
        i += 1;
    }

    out
}

pub fn stage_a_trace_claims_v3(
    claims: &[EmpiricalClaimInput],
    retrieved_chunks: &[Chunk],
) -> Vec<TracedClaim> {
    let canonical_chunks: Vec<(&Chunk, String)> = retrieved_chunks
        .iter()
        .map(|ch| (ch, canonicalize_stage_a_text(&ch.text)))
        .collect();

    let mut traced_claims = Vec::with_capacity(claims.len());

    for (c_idx, c) in claims.iter().enumerate() {
        let claim_id = format!("C{}", c_idx + 1);
        let mut traced_witnesses = Vec::new();
        let mut structural_errors = Vec::new();

        if c.status == ClaimStatus::UnsupportedBySources {
            if !c.evidence_witnesses.is_empty() {
                structural_errors.push("STRAY_WITNESS_ON_UNSUPPORTED".to_string());
            }
        } else {
            if c.evidence_witnesses.is_empty() {
                structural_errors.push("MISSING_WITNESS_QUOTES".to_string());
            }
            for (w_idx, w) in c.evidence_witnesses.iter().enumerate() {
                let canon_quote = canonicalize_stage_a_text(&w.source_quote);
                let matched = if !canon_quote.is_empty() {
                    canonical_chunks
                        .iter()
                        .find(|(_, canon_text)| canon_text.contains(&canon_quote))
                        .map(|(ch, _)| *ch)
                } else {
                    None
                };

                traced_witnesses.push(TracedWitness {
                    witness_id: format!("{}_W{}", claim_id, w_idx + 1),
                    stance: w.stance,
                    source_quote: w.source_quote.clone(),
                    stage_a_verbatim_ok: matched.is_some(),
                    traced_chunk_id: matched.map(|ch| ch.chunk_id.clone()),
                    traced_source_tier: matched.map(|ch| ch.source_tier),
                });
            }
        }

        let stage_a_all_ok = structural_errors.is_empty()
            && traced_witnesses.iter().all(|w| w.stage_a_verbatim_ok);

        traced_claims.push(TracedClaim {
            claim_id,
            claim: c.claim.clone(),
            claimed_status: c.status,
            structural_errors,
            stage_a_all_ok,
            witnesses: traced_witnesses,
        });
    }

    traced_claims
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{EvidenceWitnessInput, SourceTier, Stance};

    fn messy_pdf_chunk() -> Chunk {
        Chunk {
            chunk_id: "QUMRAN_PDF_PG1".to_string(),
            doc_id: "QUMRAN_PDF".to_string(),
            doc_title: "Qumran Academic PDF".to_string(),
            source_tier: SourceTier::PeerReviewed,
            parent_context: "Dead Sea Scrolls Qumran 1QIsaa dating".to_string(),
            section: "Page 1".to_string(),
            text: "Radiocarbon and paleo-\n  graphic \u{FB01}ndings on \u{201C}1QIsaa\u{201D}\u{2014}the scribe\u{2019}s Great Isaiah\n   Scroll\u{2014}date the parchment to 202\u{2013}\n  107 BCE.".to_string(),
        }
    }

    #[test]
    fn canonicalizes_pdf_hyphens_ligatures_quotes_dashes_and_whitespace() {
        let raw = "  Radiocarbon   and paleo-\n  graphic \u{FB01}ndings on \u{201C}1QIsaa\u{201D}\u{2014}the scribe\u{2019}s scroll\u{2014}202\u{2013}\n  107 BCE. \t\r\n ";
        let expected =
            "Radiocarbon and paleographic findings on \"1QIsaa\"-the scribe's scroll-202-107 BCE.";
        assert_eq!(canonicalize_stage_a_text(raw), expected);
    }

    #[test]
    fn rejects_whitespace_only_quote() {
        let chunks = vec![messy_pdf_chunk()];
        let claims = vec![EmpiricalClaimInput {
            claim: "Blank quote must fail.".to_string(),
            status: ClaimStatus::Supported,
            evidence_witnesses: vec![EvidenceWitnessInput {
                stance: Stance::Supports,
                source_quote: "   \n\t  ".to_string(),
            }],
        }];
        let traced = stage_a_trace_claims_v3(&claims, &chunks);
        assert!(!traced[0].stage_a_all_ok);
        assert!(!traced[0].witnesses[0].stage_a_verbatim_ok);
        assert_eq!(traced[0].witnesses[0].traced_chunk_id, None);
    }

    #[test]
    fn matches_messy_pdf_but_rejects_one_digit_or_one_letter_alteration() {
        let chunks = vec![messy_pdf_chunk()];

        let ok_claims = vec![EmpiricalClaimInput {
            claim: "1QIsaa dates to 202-107 BCE.".to_string(),
            status: ClaimStatus::Supported,
            evidence_witnesses: vec![EvidenceWitnessInput {
                stance: Stance::Supports,
                source_quote: "Radiocarbon and paleographic findings on \"1QIsaa\"-the scribe's Great Isaiah Scroll-date the parchment to 202-107 BCE.".to_string(),
            }],
        }];
        let ok_res = stage_a_trace_claims_v3(&ok_claims, &chunks);
        assert!(ok_res[0].stage_a_all_ok);
        assert_eq!(
            ok_res[0].witnesses[0].traced_chunk_id.as_deref(),
            Some("QUMRAN_PDF_PG1")
        );

        let digit_altered = vec![EmpiricalClaimInput {
            claim: "1QIsaa dates to 202-108 BCE.".to_string(),
            status: ClaimStatus::Supported,
            evidence_witnesses: vec![EvidenceWitnessInput {
                stance: Stance::Supports,
                source_quote: "Radiocarbon and paleographic findings on \"1QIsaa\"-the scribe's Great Isaiah Scroll-date the parchment to 202-108 BCE.".to_string(),
            }],
        }];
        assert!(!stage_a_trace_claims_v3(&digit_altered, &chunks)[0].stage_a_all_ok);

        let letter_altered = vec![EmpiricalClaimInput {
            claim: "1QIsaa dates to 202-107 BCE.".to_string(),
            status: ClaimStatus::Supported,
            evidence_witnesses: vec![EvidenceWitnessInput {
                stance: Stance::Supports,
                source_quote: "Radiocarbon and paleographic findings on \"1QIsaa\"-the scribe's Great Isaiah Scrolls-date the parchment to 202-107 BCE.".to_string(),
            }],
        }];
        assert!(!stage_a_trace_claims_v3(&letter_altered, &chunks)[0].stage_a_all_ok);
    }
}
