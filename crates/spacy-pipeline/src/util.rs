//! Port of the `spacy/util.py` span helpers used at inference (spaCy
//! v3.8.21). Shared with the rule-based span components (span_ruler,
//! entity_ruler).

use spacy_core::SpanData;

/// Port of `spacy.util.filter_spans`: remove duplicates/overlaps preferring
/// the (first) longest span. Sort key `(end - start, -start)` sorted
/// REVERSE (longest first, ties: smaller start first — Python's stable sort
/// keeps input order for full ties), then greedily keep spans whose token
/// range is unclaimed, and finally sort the survivors by start (stable).
pub fn filter_spans(spans: &[SpanData]) -> Vec<SpanData> {
    // sorted(spans, key=(len, -start), reverse=True) — stable
    let mut sorted_spans: Vec<SpanData> = spans.to_vec();
    sorted_spans.sort_by(|a, b| {
        let la = a.end - a.start;
        let lb = b.end - b.start;
        lb.cmp(&la).then(a.start.cmp(&b.start))
    });
    let mut result: Vec<SpanData> = Vec::new();
    let mut seen_tokens: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for span in sorted_spans {
        // Check for end - 1 here because boundaries are inclusive
        if !seen_tokens.contains(&span.start)
            && !seen_tokens.contains(&(span.end.saturating_sub(1)))
        {
            result.push(span);
            for t in span.start..span.end {
                seen_tokens.insert(t);
            }
        }
    }
    result.sort_by_key(|span| span.start);
    result
}
