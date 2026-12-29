const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "by", "that", "this", "it", "as",
    "from", "what", "how", "why", "did", "do", "does", "not", "their", "they",
];

fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

pub fn normalize_word(w: &str) -> String {
    if w.len() > 4
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

/// Exact parity with Python's `re.findall(r"[a-z0-9]+", text.lower())` + stopword filter + bigrams.
pub fn tokenize_v2(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut raw_words: Vec<&str> = Vec::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in lower.char_indices() {
        let is_alnum = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        match (start, is_alnum) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                raw_words.push(&lower[s..idx]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        raw_words.push(&lower[s..]);
    }

    let unigrams: Vec<String> = raw_words
        .into_iter()
        .filter(|w| w.len() > 1 && !is_stopword(w))
        .map(normalize_word)
        .collect();

    let mut tokens = Vec::with_capacity(unigrams.len().saturating_mul(2));
    tokens.extend(unigrams.iter().cloned());

    for pair in unigrams.windows(2) {
        tokens.push(format!("{}_{}", pair[0], pair[1]));
    }

    tokens
}
