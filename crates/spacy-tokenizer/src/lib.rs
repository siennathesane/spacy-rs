//! Port of `spacy/tokenizer.pyx` + English rule data (spacy/lang/*),
//! spaCy v3.8.21.
//!
//! The pipeline mirrors the Cython implementation exactly:
//!
//! 1. `_tokenize_affixes`: scan the text alternating whitespace / non-whitespace
//!    runs (Python `str.isspace` semantics, which include U+001C-U+001F). A
//!    run of exactly one ASCII space just marks the previous token `spacy`;
//!    any other whitespace run becomes its own chunk. Each chunk first tries
//!    the special-case table (exact string), then `_tokenize`.
//! 2. `_tokenize` = `_split_affixes` (prefix/suffix strip loop with
//!    special-case short-circuits, faithful to the `pre_len`/`suf_len`/
//!    `minus_pre`/`minus_suf` bookkeeping) + `_attach_tokens` (prefixes in
//!    order, special-case/token_match/url_match residual, infix finditer
//!    split skipping matches at position 0, suffixes in reverse order).
//!    All pushes have `spacy = false`.
//! 3. `_apply_special_cases`: the PhraseMatcher stage. Exceptions whose rule
//!    text has an affix match or contains a space (with the default
//!    `faster_heuristics`) are matched as ORTH token sequences over the
//!    finished doc; overlapping matches are resolved longest-first,
//!    leftmost-then, and matched spans whose concatenated text equals the
//!    rule text are replaced by the exception tokens (last token inherits
//!    the span's trailing-space flag).
//!
//! Regexes are compiled with fancy-regex: the English prefix alternation
//! contains a lookahead (`^\+(?![0-9])`), the suffix alternation contains
//! lookbehinds, the infix alternation contains lookbehinds and the URL
//! pattern contains both, so no pattern is expressible with the linear-time
//! `regex` crate alone. fancy-regex alternation is leftmost-first (ordered),
//! matching Python `re` semantics; `.find` is leftmost-match like
//! `re.search`, and anchoring at position 0 (`re.match`) is enforced by
//! checking `m.start() == 0`. The composed pattern strings are the exact
//! strings Python's `util.compile_prefix_regex`/`compile_suffix_regex`/
//! `compile_infix_regex` produce (verified against the en_core_web_sm-3.8.0
//! model blob in the differential tests).
//!
//! Offsets are byte offsets throughout (Python uses code-point offsets); the
//! algorithm is unit-agnostic as long as every slice/comparison uses the same
//! units, which it does here.

use spacy_core::Doc;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub mod lang;

pub const EN_RULES_JSON: &str = include_str!("data/en_rules.json");
pub const EN_EXCEPTIONS_JSON: &str = include_str!("data/en_exceptions.json");
pub const EN_STOP_WORDS_JSON: &str = include_str!("data/en_stop_words.json");

/// Flat error type for the tokenizer crate. Hand-rolled on purpose: no
/// anyhow/thiserror, no nested error trees (see crates/spacy-nn/src/lib.rs).
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(String),
    Msgpack(String),
    Regex { pattern: String, msg: String },
    /// Mirrors spaCy Errors.E997 / E056: exception ORTHs don't concatenate to
    /// the rule text (or Errors.E1005: attrs beyond ORTH/NORM).
    InvalidRule(String),
    /// Unknown language code in [`lang::try_rules`]; the message lists all
    /// supported codes.
    UnknownLanguage(String),
    /// Mirrors spaCy Errors.E194: destructive segmentation output cannot be
    /// aligned with the original text (`util.get_words_and_spaces`).
    Segmentation(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::Msgpack(e) => write!(f, "msgpack error: {e}"),
            Error::Regex { pattern, msg } => {
                write!(f, "regex compile failed for {pattern:?}: {msg}")
            }
            Error::InvalidRule(why) => write!(f, "invalid tokenizer rule: {why}"),
            Error::UnknownLanguage(code) => write!(
                f,
                "unknown language code {code:?}; supported codes: {}",
                lang::supported_codes().join(", ")
            ),
            Error::Segmentation(why) => write!(f, "segmentation error: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A single tokenizer exception: match text -> list of ORTH (and optional
/// NORM) specs. Port of a `spacy.lang.tokenizer_exceptions` entry.
#[derive(Debug, Clone)]
pub struct Exception {
    pub text: String,
    /// The ORTH of each token the rule expands to, in order.
    pub orths: Vec<String>,
    /// Per-orth NORM value (spaCy exceptions carry NORM for downstream
    /// normalization; tokenization itself only uses ORTH).
    pub norms: Vec<Option<String>>,
    /// Extra per-rule flags kept verbatim for compatibility; the v3 tokenizer
    /// rejects anything beyond ORTH/NORM (Errors.E1005), so this stays empty.
    pub flags: Vec<(String, String)>,
}

impl Exception {
    /// Validate like `Tokenizer._validate_special_case` (Errors.E997): the
    /// ORTHs must concatenate to exactly the rule text.
    fn validate(&self) -> Result<()> {
        let joined: String = self.orths.concat();
        if joined != self.text {
            return Err(Error::InvalidRule(format!(
                "ORTHs {joined:?} do not match rule text {:?}",
                self.text
            )));
        }
        Ok(())
    }
}

/// Language-specific rule data. Port of the English `Defaults` (and the
/// plumbing `create_tokenizer` feeds into `Tokenizer.__init__`).
#[derive(Debug, Clone)]
pub struct LangRules {
    /// Final (post-substitution) prefix regex pieces; joined as
    /// `"^" + piece` alternations exactly like `util.compile_prefix_regex`.
    pub prefixes: Vec<String>,
    /// Final suffix pieces; joined as `piece + "$"`.
    pub suffixes: Vec<String>,
    /// Final infix pieces; joined verbatim.
    pub infixes: Vec<String>,
    pub exceptions: Vec<Exception>,
    /// Compiled with Python `re.match` semantics (anchored at start).
    pub token_match: Option<String>,
    /// Compiled with Python `re.match` semantics; the English URL pattern.
    pub url_match: Option<String>,
    pub stop_words: HashSet<String>,
    /// v3.8.21 ships no per-language token filters for English (the historical
    /// quote-splitting filter does not exist in this version); the seam is
    /// kept for other languages/custom installs. Currently always empty.
    pub filters: Vec<String>,
    /// Python `faster_heuristics` (default True): restrict the PhraseMatcher
    /// stage to exceptions with an affix match or a space in the rule text.
    pub faster_heuristics: bool,
}

impl Default for LangRules {
    fn default() -> Self {
        LangRules {
            prefixes: Vec::new(),
            suffixes: Vec::new(),
            infixes: Vec::new(),
            exceptions: Vec::new(),
            token_match: None,
            url_match: None,
            stop_words: HashSet::new(),
            filters: Vec::new(),
            faster_heuristics: true,
        }
    }
}

/// Compile `pieces` into the joined pattern Python builds in
/// `spacy.util.compile_{prefix,suffix,infix}_regex`: empty/whitespace-only
/// pieces are skipped; prefixes are anchored as `"^" + piece`, suffixes as
/// `piece + "$"`, infixes verbatim.
fn compile_joined(pieces: &[String], anchor: &str, anchor_at_start: bool) -> Option<fancy_regex::Regex> {
    let kept: Vec<&str> = pieces
        .iter()
        .map(|s| s.as_str())
        .filter(|p| !p.trim().is_empty())
        .collect();
    if kept.is_empty() {
        return None;
    }
    let anchored = |p: &str| {
        if anchor_at_start {
            format!("{anchor}{p}")
        } else {
            format!("{p}{anchor}")
        }
    };
    let pattern = kept
        .iter()
        .map(|p| anchored(p))
        .collect::<Vec<_>>()
        .join("|");
    Some(compile_regex(&pattern))
}

fn compile_regex(pattern: &str) -> fancy_regex::Regex {
    fancy_regex::Regex::new(pattern)
        .unwrap_or_else(|e| panic!("tokenizer pattern failed to compile: {pattern:?}: {e}"))
}

/// Python `re.match` semantics: the match must start at position 0.
fn re_match(re: &fancy_regex::Regex, s: &str) -> bool {
    re.find(s)
        .ok()
        .flatten()
        .map_or(false, |m| m.start() == 0)
}

/// Python `str.isspace()` includes U+001C-U+001F (bidirectional B/S classes),
/// which Rust's `char::is_whitespace` (Unicode White_Space property) does not.
/// Public for the tokenizer.explain consumer (crates/spacy): Python
/// `str.isspace()` semantics including the U+001C-U+001F difference.
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Port of `spacy.tokenizer.Tokenizer`.
pub struct Tokenizer {
    pub vocab: Arc<spacy_core::Vocab>,
    pub rules: LangRules,
    pub prefix_re: Option<fancy_regex::Regex>,
    pub suffix_re: Option<fancy_regex::Regex>,
    pub infix_re: Option<fancy_regex::Regex>,
    pub token_match: Option<fancy_regex::Regex>,
    pub url_match: Option<fancy_regex::Regex>,
    /// All special cases keyed by literal rule text (the Cython `_specials`
    /// PreshMap keyed by hash; string keys are equivalent here).
    pub exceptions: BTreeMap<String, Exception>,
    pub faster_heuristics: bool,
    /// Exceptions registered with the PhraseMatcher stage: (rule text, phrase
    /// token ORTHs). Built exactly like `add_special_case` — the phrase is
    /// `_tokenize_affixes(rule_text, with_special_cases=False)` — and in
    /// sorted-key order like `_load_special_cases`.
    pub special_phrases: Vec<(String, Vec<String>)>,
}

impl Tokenizer {
    /// Port of `Tokenizer.__call__`. Produces words/spaces and builds the Doc
    /// via `Doc::from_words_spaces` (the exact seam the Cython version uses
    /// via `Doc(vocab, words=..., spaces=...)`), then applies the fused
    /// exception tokens' NORM overrides (make_fused_token sets TokenC.norm
    /// for specs carrying NORM; tokens without a NORM spec keep the lexeme
    /// norm).
    pub fn tokenize(&self, text: &str) -> Doc {
        let (words, spaces, norms) = self.tokenize_with_norms(text);
        let word_refs: Vec<&str> = words.iter().map(|w| w.as_str()).collect();
        let mut doc = Doc::from_words_spaces(&self.vocab, &word_refs, &spaces);
        for (i, norm) in norms.iter().enumerate() {
            if let Some(norm) = norm {
                doc.set_norm_override(i, self.vocab.strings.add(norm));
            }
        }
        doc
    }

    /// Words + trailing-space flags without building a `Doc` (the Cython code
    /// path is `_tokenize_affixes` + `_apply_special_cases`; the Doc is
    /// assembled from exactly these two arrays).
    pub fn tokenize_words_spaces(&self, text: &str) -> (Vec<String>, Vec<bool>) {
        let (words, spaces, _) = self.tokenize_with_norms(text);
        (words, spaces)
    }

    /// Like `tokenize_words_spaces`, additionally returning the per-token
    /// NORM overrides produced by fused exception tokens (`Some(norm)` where
    /// the exception spec carries NORM; `None` = keep the lexeme norm).
    pub fn tokenize_with_norms(&self, text: &str) -> (Vec<String>, Vec<bool>, Vec<Option<String>>) {
        let (mut words, mut spaces, mut norms) = self.tokenize_affixes(text, true);
        self.apply_special_cases(&mut words, &mut spaces, &mut norms);
        (words, spaces, norms)
    }

    /// Build from language rules. Equivalent to `Tokenizer(vocab, rules=...,
    /// prefix_search=..., ...)` with `util.compile_*_regex` composition.
    pub fn new(vocab: Arc<spacy_core::Vocab>, rules: LangRules) -> Tokenizer {
        let faster_heuristics = rules.faster_heuristics;
        Self::build(vocab, rules, faster_heuristics)
    }

    fn build(
        vocab: Arc<spacy_core::Vocab>,
        rules: LangRules,
        faster_heuristics: bool,
    ) -> Tokenizer {
        // Order mirrors Tokenizer.__init__: the regex callables are set
        // before the special cases are loaded (add_special_case consults
        // find_prefix/find_infix/find_suffix).
        let prefix_re = compile_joined(&rules.prefixes, "^", true);
        let suffix_re = compile_joined(&rules.suffixes, "$", false);
        let infix_re = compile_joined(&rules.infixes, "", false);
        let token_match = rules.token_match.as_deref().map(compile_regex);
        let url_match = rules.url_match.as_deref().map(compile_regex);
        let mut exceptions = BTreeMap::new();
        for exc in &rules.exceptions {
            exceptions.insert(exc.text.clone(), exc.clone());
        }
        let mut t = Tokenizer {
            vocab,
            rules,
            prefix_re,
            suffix_re,
            infix_re,
            token_match,
            url_match,
            exceptions,
            faster_heuristics,
            special_phrases: Vec::new(),
        };
        // `add_special_case`: register with the PhraseMatcher unless
        // faster_heuristics and the rule text has no affix match and no
        // space. Iteration order is sorted keys (BTreeMap), like
        // `_load_special_cases`'s `sorted(special_cases.items())`.
        for key in t.exceptions.keys() {
            let has_affix =
                t.find_prefix(key) != 0 || !t.find_infix(key).is_empty() || t.find_suffix(key) != 0;
            if !faster_heuristics || has_affix || key.contains(' ') {
                let (phrase, _, _) = t.tokenize_affixes(key, false);
                t.special_phrases.push((key.clone(), phrase));
            }
        }
        t
    }

    /// Port of `_tokenize_affixes`. Returns words, trailing-space flags and
    /// the per-token NORM overrides (`None` = unset).
    fn tokenize_affixes(
        &self,
        text: &str,
        with_special_cases: bool,
    ) -> (Vec<String>, Vec<bool>, Vec<Option<String>>) {
        let mut words = Vec::new();
        let mut spaces = Vec::new();
        let mut norms = Vec::new();
        if text.chars().count() >= (1usize << 30) {
            // Python raises Errors.E025; unreachable for real inputs.
            panic!("text too long to tokenize (>= 2**30 characters)");
        }
        if text.is_empty() {
            return (words, spaces, norms);
        }
        let mut in_ws = py_isspace(text.chars().next().unwrap());
        let mut start = 0usize;
        for (idx, uc) in text.char_indices() {
            if py_isspace(uc) != in_ws {
                if start < idx {
                    let span = &text[start..idx];
                    if !self.try_specials_and_cache(
                        span,
                        &mut words,
                        &mut spaces,
                        &mut norms,
                        with_special_cases,
                    ) {
                        self.tokenize_chunk(
                            span,
                            &mut words,
                            &mut spaces,
                            &mut norms,
                            with_special_cases,
                        );
                    }
                }
                if uc == ' ' {
                    if let Some(last) = spaces.last_mut() {
                        *last = true;
                    }
                    start = idx + 1;
                } else {
                    start = idx;
                }
                in_ws = !in_ws;
            }
        }
        if start < text.len() {
            let span = &text[start..];
            if !self.try_specials_and_cache(span, &mut words, &mut spaces, &mut norms, with_special_cases)
            {
                self.tokenize_chunk(span, &mut words, &mut spaces, &mut norms, with_special_cases);
            }
            // Faithful final defensive line:
            //   doc.c[doc.length - 1].spacy = string[-1] == " " and not in_ws
            if let Some(last) = spaces.last_mut() {
                *last = text.ends_with(' ') && !in_ws;
            }
        }
        (words, spaces, norms)
    }

    /// Port of `_tokenize` = `_split_affixes` + `_attach_tokens`. The
    /// result cache (`_cache`) is omitted: it is a performance-only
    /// structure with no effect on output.
    fn tokenize_chunk<'a>(
        &'a self,
        chunk: &'a str,
        words: &mut Vec<String>,
        spaces: &mut Vec<bool>,
        norms: &mut Vec<Option<String>>,
        with_special_cases: bool,
    ) {
        let mut prefixes: Vec<&'a str> = Vec::new();
        let mut suffixes: Vec<&'a str> = Vec::new();
        let mut string = chunk;
        let mut last_size = 0usize;
        while !string.is_empty() && string.len() != last_size {
            if self
                .token_match
                .as_ref()
                .map_or(false, |re| re_match(re, string))
            {
                break;
            }
            if with_special_cases && self.exceptions.contains_key(string) {
                break;
            }
            last_size = string.len();
            let pre_len = self.find_prefix(string);
            let mut minus_pre = "";
            if pre_len != 0 {
                let prefix = &string[..pre_len];
                minus_pre = &string[pre_len..];
                if !minus_pre.is_empty()
                    && with_special_cases
                    && self.exceptions.contains_key(minus_pre)
                {
                    prefixes.push(prefix);
                    string = minus_pre;
                    break;
                }
            }
            // Note the faithful quirk: the suffix regex runs on
            // `string[pre_len..]` but the suffix is cut from the full string.
            let suf_len = self.find_suffix(&string[pre_len..]);
            let mut minus_suf = "";
            if suf_len != 0 {
                let suffix = &string[string.len() - suf_len..];
                minus_suf = &string[..string.len() - suf_len];
                if !minus_suf.is_empty()
                    && with_special_cases
                    && self.exceptions.contains_key(minus_suf)
                {
                    suffixes.push(suffix);
                    string = minus_suf;
                    break;
                }
            }
            if pre_len != 0 && suf_len != 0 && pre_len + suf_len <= string.len() {
                prefixes.push(&string[..pre_len]);
                suffixes.push(&string[string.len() - suf_len..]);
                string = &string[pre_len..string.len() - suf_len];
            } else if pre_len != 0 {
                prefixes.push(&string[..pre_len]);
                string = minus_pre;
            } else if suf_len != 0 {
                suffixes.push(&string[string.len() - suf_len..]);
                string = minus_suf;
            }
        }
        self.attach_tokens(
            string,
            &prefixes,
            &suffixes,
            words,
            spaces,
            norms,
            with_special_cases,
        );
    }

    /// Port of `_attach_tokens`.
    fn attach_tokens<'a>(
        &'a self,
        string: &'a str,
        prefixes: &[&'a str],
        suffixes: &[&'a str],
        words: &mut Vec<String>,
        spaces: &mut Vec<bool>,
        norms: &mut Vec<Option<String>>,
        with_special_cases: bool,
    ) {
        for prefix in prefixes {
            push_token(prefix, None, words, spaces, norms);
        }
        if !string.is_empty() {
            if self.try_specials_and_cache(string, words, spaces, norms, with_special_cases) {
                // pass
            } else if self
                .token_match
                .as_ref()
                .map_or(false, |re| re_match(re, string))
                || self
                    .url_match
                    .as_ref()
                    .map_or(false, |re| re_match(re, string))
            {
                // Always pushing with spacy=false; the caller fixes up the
                // outermost space (see spaCy Issue #859).
                push_token(string, None, words, spaces, norms);
            } else {
                let matches = self.find_infix(string);
                if matches.is_empty() {
                    push_token(string, None, words, spaces, norms);
                } else {
                    let mut start = 0usize;
                    // Faithful: `start_before_infixes` is never updated inside
                    // the loop, so only matches starting at position 0 are
                    // skipped.
                    let start_before_infixes = 0usize;
                    for &(infix_start, infix_end) in &matches {
                        if infix_start == start_before_infixes {
                            continue;
                        }
                        if infix_start != start {
                            push_token(&string[start..infix_start], None, words, spaces, norms);
                        }
                        if infix_start != infix_end {
                            push_token(&string[infix_start..infix_end], None, words, spaces, norms);
                        }
                        start = infix_end;
                    }
                    let span = &string[start..];
                    if !span.is_empty() {
                        push_token(span, None, words, spaces, norms);
                    }
                }
            }
        }
        for suffix in suffixes.iter().rev() {
            push_token(suffix, None, words, spaces, norms);
        }
    }

    /// Port of `_try_specials_and_cache` (specials half; the cache half is
    /// output-invariant and omitted). Pushes the fused exception tokens with
    /// their NORM overrides (make_fused_token wrote NORM into TokenC.norm).
    fn try_specials_and_cache(
        &self,
        span: &str,
        words: &mut Vec<String>,
        spaces: &mut Vec<bool>,
        norms: &mut Vec<Option<String>>,
        with_special_cases: bool,
    ) -> bool {
        if with_special_cases {
            if let Some(exc) = self.exceptions.get(span) {
                for (orth, norm) in exc.orths.iter().zip(exc.norms.iter()) {
                    push_token(orth, norm.as_deref(), words, spaces, norms);
                }
                return true;
            }
        }
        false
    }

    /// Port of `find_prefix`: length of the matched prefix (0 if none).
    fn find_prefix(&self, string: &str) -> usize {
        match &self.prefix_re {
            None => 0,
            Some(re) => re
                .find(string)
                .ok()
                .flatten()
                .map_or(0, |m| m.end() - m.start()),
        }
    }

    /// Port of `find_suffix`: length of the matched suffix (0 if none).
    fn find_suffix(&self, string: &str) -> usize {
        match &self.suffix_re {
            None => 0,
            Some(re) => re
                .find(string)
                .ok()
                .flatten()
                .map_or(0, |m| m.end() - m.start()),
        }
    }

    /// Port of `find_infix`: non-overlapping byte ranges, left to right.
    fn find_infix(&self, string: &str) -> Vec<(usize, usize)> {
        match &self.infix_re {
            None => Vec::new(),
            Some(re) => re
                .find_iter(string)
                .filter_map(|m| m.ok())
                .map(|m| (m.start(), m.end()))
                .collect(),
        }
    }

    /// Port of `_apply_special_cases` (PhraseMatcher stage): find exception
    /// token sequences in the finished doc, filter overlaps longest-first,
    /// and replace each surviving span by the exception registered under the
    /// span's own text.
    fn apply_special_cases(
        &self,
        words: &mut Vec<String>,
        spaces: &mut Vec<bool>,
        norms: &mut Vec<Option<String>>,
    ) {
        if words.is_empty() || self.special_phrases.is_empty() {
            return;
        }
        // PhraseMatcher.find_matches: all occurrences of every registered
        // phrase (ORTH sequences, spaces not compared). Matches are plain
        // (start, end) spans — the Cython SpanC carries no rule reference.
        let mut matches: Vec<(usize, usize)> = Vec::new();
        for (_, phrase) in &self.special_phrases {
            let n = phrase.len();
            if n == 0 || n > words.len() {
                continue;
            }
            for i in 0..=words.len() - n {
                if words[i..i + n].iter().zip(phrase.iter()).all(|(w, p)| w == p) {
                    matches.push((i, i + n));
                }
            }
        }
        if matches.is_empty() {
            return;
        }
        // `_filter_special_spans`: sort by (length asc, start desc) per
        // len_start_cmp, walk in reverse (longest first, ties leftmost), keep
        // spans whose start and end-1 token indices are unseen, then re-sort
        // by start (start_cmp). Note the faithful quirk: seen-token insertion
        // happens for EVERY span, even dropped ones — a dropped middle span
        // still blocks later overlaps. (The Cython std::sort is unstable, but
        // fully-equal spans are indistinguishable here, so the tie order has
        // no observable effect.)
        matches.sort_by(|a, b| {
            let la = a.1 - a.0;
            let lb = b.1 - b.0;
            la.cmp(&lb).then_with(|| b.0.cmp(&a.0))
        });
        let mut seen: HashSet<usize> = HashSet::new();
        let mut filtered: Vec<(usize, usize)> = Vec::new();
        for &(start, end) in matches.iter().rev() {
            let keep = !seen.contains(&start) && !seen.contains(&(end - 1));
            for k in start..end {
                seen.insert(k);
            }
            if keep {
                filtered.push((start, end));
            }
        }
        filtered.sort_by_key(|&(s, _e)| s);
        let by_start: HashMap<usize, (usize, usize)> =
            filtered.into_iter().map(|m| (m.0, m)).collect();
        // `_prepare_special_spans` + `_retokenize_special_spans`.
        let mut out_words = Vec::with_capacity(words.len());
        let mut out_spaces = Vec::with_capacity(words.len());
        let mut out_norms = Vec::with_capacity(words.len());
        let mut i = 0usize;
        while i < words.len() {
            if let Some(&(s, e)) = by_start.get(&i) {
                // Span.text: text_with_ws minus the last token's trailing
                // whitespace (see span.pyx). The Cython code then looks the
                // rule up BY SPAN TEXT (`self._rules.get(span.text)` /
                // `_specials.get(hash_string(span.text))`) and copies the
                // original tokens when the lookup fails. Looking up by span
                // text (rather than by which registered phrase matched) is
                // load-bearing when several exception keys tokenize to the
                // same token sequence (e.g. es "Ee. Uu." / "Ee.Uu.").
                let mut span_text = String::new();
                for j in s..e {
                    span_text.push_str(&words[j]);
                    if spaces[j] {
                        span_text.push(' ');
                    }
                }
                if s < e && spaces[e - 1] {
                    span_text.pop();
                }
                if let Some(exc) = self.exceptions.get(span_text.as_str()) {
                    // Replacement tokens come from the fused cached rule:
                    // ORTH for the word, NORM for the norm override.
                    for (orth, norm) in exc.orths.iter().zip(exc.norms.iter()) {
                        out_words.push(orth.clone());
                        out_spaces.push(false);
                        out_norms.push(norm.clone());
                    }
                    // The last replacement token inherits the span's
                    // original trailing-space flag (orig_final_spacy).
                    if let Some(last) = out_spaces.last_mut() {
                        *last = spaces[e - 1];
                    }
                    i = e;
                    continue;
                }
            }
            out_words.push(words[i].clone());
            out_spaces.push(spaces[i]);
            out_norms.push(norms[i].clone());
            i += 1;
        }
        *words = out_words;
        *spaces = out_spaces;
        *norms = out_norms;
    }
}

fn push_token(
    word: &str,
    norm: Option<&str>,
    words: &mut Vec<String>,
    spaces: &mut Vec<bool>,
    norms: &mut Vec<Option<String>>,
) {
    words.push(word.to_string());
    spaces.push(false);
    norms.push(norm.map(|n| n.to_string()));
}

/// English rule tables (patterns + exceptions), ported verbatim from
/// spacy/lang/en and spacy/lang/punctuation etc. The pattern pieces are the
/// exact composed strings the Python language defaults build (dumped from
/// spaCy v3.8.21 into `src/data/en_rules.json`; the lookbehind/lookahead
/// pieces from `lang/punctuation.py` with the char-class constants already
/// substituted). Exceptions are the full `TOKENIZER_EXCEPTIONS` (base +
/// English + curly-apostrophe expansion), dumped from `nlp.tokenizer.rules`.
pub mod en {
    use super::{Error, Exception, LangRules, Result};
    use std::collections::HashSet;

    /// Parse the embedded English rule tables.
    pub fn try_rules() -> Result<LangRules> {
        let rules_json: serde_json::Value =
            serde_json::from_str(super::EN_RULES_JSON).map_err(|e| Error::Json(e.to_string()))?;
        let exc_json: serde_json::Value = serde_json::from_str(super::EN_EXCEPTIONS_JSON)
            .map_err(|e| Error::Json(e.to_string()))?;
        let stop_json: serde_json::Value = serde_json::from_str(super::EN_STOP_WORDS_JSON)
            .map_err(|e| Error::Json(e.to_string()))?;

        let strings = |v: Option<&serde_json::Value>| -> Result<Vec<String>> {
            let v = v.ok_or_else(|| Error::Json("missing key".into()))?;
            let arr = v
                .as_array()
                .ok_or_else(|| Error::Json("expected array".into()))?;
            arr.iter()
                .map(|x| x.as_str().map(|s| s.to_string()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::Json("expected array of strings".into()))
        };

        let prefixes = strings(rules_json.get("prefixes"))?;
        let suffixes = strings(rules_json.get("suffixes"))?;
        let infixes = strings(rules_json.get("infixes"))?;
        let token_match = rules_json
            .get("token_match")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        // Python compiles `(?u) + URL_PATTERN` (lang/tokenizer_exceptions.py).
        let url_match = rules_json
            .get("url_pattern")
            .and_then(|v| v.as_str())
            .map(|s| format!("(?u){s}"));

        let mut exceptions = Vec::new();
        let obj = exc_json
            .as_object()
            .ok_or_else(|| Error::Json("exceptions: expected object".into()))?;
        for (text, specs) in obj {
            let specs = specs
                .as_array()
                .ok_or_else(|| Error::Json(format!("exceptions[{text:?}]: expected array")))?;
            let mut orths = Vec::with_capacity(specs.len());
            let mut norms = Vec::with_capacity(specs.len());
            for spec in specs {
                let pair = spec.as_array().ok_or_else(|| {
                    Error::Json(format!("exceptions[{text:?}]: expected spec pairs"))
                })?;
                if pair.len() != 2 {
                    return Err(Error::Json(format!(
                        "exceptions[{text:?}]: expected [orth, norm] pairs"
                    )));
                }
                let orth = pair[0].as_str().ok_or_else(|| {
                    Error::Json(format!("exceptions[{text:?}]: orth must be a string"))
                })?;
                let norm = pair[1].as_str().map(|s| s.to_string());
                orths.push(orth.to_string());
                norms.push(norm);
            }
            let exc = Exception {
                text: text.clone(),
                orths,
                norms,
                flags: Vec::new(),
            };
            exc.validate()?;
            exceptions.push(exc);
        }

        let stop_words: HashSet<String> = stop_json
            .as_array()
            .ok_or_else(|| Error::Json("stop words: expected array".into()))?
            .iter()
            .map(|v| v.as_str().map(|s| s.to_string()))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Json("stop words: expected strings".into()))?
            .into_iter()
            .collect();

        Ok(LangRules {
            prefixes,
            suffixes,
            infixes,
            exceptions,
            token_match,
            url_match,
            stop_words,
            filters: Vec::new(),
            faster_heuristics: true,
        })
    }

    /// English rule tables; panics only if the embedded data is malformed
    /// (a static-data bug, not an input condition).
    pub fn rules() -> LangRules {
        try_rules().expect("embedded English tokenizer rules are valid")
    }
}

// ---------------------------------------------------------------------------
// Serialization: the `tokenizer` blob saved in spaCy model directories.
// Python writes it via Tokenizer.to_bytes as a msgpack map:
//   {prefix_search: str|None, suffix_search: str|None, infix_finditer:
//    str|None, token_match: str|None, url_match: str|None,
//    exceptions: {chunk: [{ORTH: str, NORM?: str}, ...]} (sorted keys),
//    faster_heuristics: bool}
// (in the shipped en_core_web_sm-3.8.0 blob the ORTH/NORM dict keys are the
// int attr ids 65/67; both spellings are accepted here).
// ---------------------------------------------------------------------------

/// Keys in the exact order `Tokenizer.to_bytes` serializes them.
const SERIALIZED_KEYS: [&str; 7] = [
    "prefix_search",
    "suffix_search",
    "infix_finditer",
    "token_match",
    "url_match",
    "exceptions",
    "faster_heuristics",
];

const ATTR_ORTH: i64 = 65;
const ATTR_NORM: i64 = 67;

impl Tokenizer {
    /// Load the tokenizer from a serialized spaCy model `tokenizer` blob
    /// (the file named `tokenizer` inside the model directory), mirroring
    /// `Tokenizer.from_bytes`: regex patterns are recompiled from their
    /// pattern strings and the rules are applied last (replacing any
    /// language defaults).
    pub fn from_serialized(vocab: &Arc<spacy_core::Vocab>, bytes: &[u8]) -> Result<Tokenizer> {
        let msg = crate::msgpack::decode(bytes).map_err(Error::Msgpack)?;
        let entries = msg
            .as_map()
            .ok_or_else(|| Error::Msgpack("tokenizer blob: expected a map".into()))?;

        let mut patterns: [Option<String>; 5] = [None, None, None, None, None];
        let mut exceptions: Vec<Exception> = Vec::new();
        let mut faster_heuristics = true;
        for (k, v) in entries {
            let key = k.as_str_value().ok_or_else(|| {
                Error::Msgpack("tokenizer blob: map keys must be strings".into())
            })?;
            match key {
                "prefix_search" | "suffix_search" | "infix_finditer" | "token_match"
                | "url_match" => {
                    let idx = SERIALIZED_KEYS
                        .iter()
                        .position(|&k| k == key)
                        .expect("key in SERIALIZED_KEYS");
                    patterns[idx] = v.as_str_value().map(|s| s.to_string());
                }
                "exceptions" => {
                    let map = v.as_map().ok_or_else(|| {
                        Error::Msgpack("tokenizer blob: exceptions must be a map".into())
                    })?;
                    // Sorted-key order (Python loads via the rules setter,
                    // which iterates sorted(special_cases.items())).
                    let mut pairs: Vec<(String, &crate::msgpack::Value)> = map
                        .iter()
                        .map(|(k, v)| {
                            let text = k.as_str_value().ok_or_else(|| {
                                Error::Msgpack(
                                    "tokenizer blob: exception keys must be strings".into(),
                                )
                            })?;
                            Ok((text.to_string(), v))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    pairs.sort_by(|a, b| a.0.cmp(&b.0));
                    for (text, specs) in pairs {
                        exceptions.push(parse_exception_specs(&text, specs)?);
                    }
                }
                "faster_heuristics" => {
                    faster_heuristics = v.as_bool().unwrap_or(true);
                }
                other => {
                    return Err(Error::Msgpack(format!(
                        "tokenizer blob: unexpected key {other:?}"
                    )));
                }
            }
        }

        let mut rules = LangRules {
            exceptions,
            token_match: patterns[3].clone(),
            url_match: patterns[4].clone(),
            faster_heuristics,
            ..LangRules::default()
        };
        // Prefix/suffix/infix are stored as compiled patterns, not piece
        // lists; re-register them as single-piece lists so the joined
        // alternation is byte-identical to the Python pattern strings.
        rules.prefixes = match &patterns[0] {
            Some(p) => vec![p.clone()],
            None => Vec::new(),
        };
        rules.suffixes = match &patterns[1] {
            Some(p) => vec![p.clone()],
            None => Vec::new(),
        };
        rules.infixes = match &patterns[2] {
            Some(p) => vec![p.clone()],
            None => Vec::new(),
        };
        Ok(Tokenizer::build(vocab.clone(), rules, faster_heuristics))
    }

    /// Load from a model directory (the file named `tokenizer` within it).
    pub fn from_model_dir(vocab: &Arc<spacy_core::Vocab>, dir: &Path) -> Result<Tokenizer> {
        let bytes = std::fs::read(dir.join("tokenizer"))?;
        Tokenizer::from_serialized(vocab, &bytes)
    }

    /// Serialize like `Tokenizer.to_bytes` (round-trippable with
    /// `from_serialized`; msgpack layout matches srsly.msgpack.dumps for
    /// these payloads, with minimal-width int/map/str encodings).
    pub fn to_serialized(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        // prefix/suffix/infix: serialize the exact compiled pattern strings
        // (like `_get_regex_pattern` in Python), or the joined alternation of
        // the rule pieces for a rules-built tokenizer.
        let joined = |pieces: &[String], anchor: &str, anchor_at_start: bool| -> String {
            pieces
                .iter()
                .filter(|p| !p.trim().is_empty())
                .map(|p| {
                    if anchor_at_start {
                        format!("{anchor}{p}")
                    } else {
                        format!("{p}{anchor}")
                    }
                })
                .collect::<Vec<_>>()
                .join("|")
        };
        let pattern_of =
            |pieces: &[String], anchor: &str, anchor_at_start: bool, re: Option<&fancy_regex::Regex>| -> String {
                match re {
                    Some(r) => r.as_str().to_string(),
                    None => joined(pieces, anchor, anchor_at_start),
                }
            };
        let prefix_pattern = pattern_of(&self.rules.prefixes, "^", true, self.prefix_re.as_ref());
        let suffix_pattern = pattern_of(&self.rules.suffixes, "$", false, self.suffix_re.as_ref());
        let infix_pattern = pattern_of(&self.rules.infixes, "", false, self.infix_re.as_ref());

        crate::msgpack::write_map(&mut out, SERIALIZED_KEYS.len() as u32);
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[0]);
        crate::msgpack::write_str(&mut out, &prefix_pattern);
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[1]);
        crate::msgpack::write_str(&mut out, &suffix_pattern);
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[2]);
        crate::msgpack::write_str(&mut out, &infix_pattern);
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[3]);
        match &self.token_match {
            Some(re) => crate::msgpack::write_str(&mut out, re.as_str()),
            None => crate::msgpack::write_nil(&mut out),
        }
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[4]);
        match &self.url_match {
            Some(re) => crate::msgpack::write_str(&mut out, re.as_str()),
            None => crate::msgpack::write_nil(&mut out),
        }
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[5]);
        crate::msgpack::write_map(&mut out, self.exceptions.len() as u32);
        for (text, exc) in self.exceptions.iter() {
            crate::msgpack::write_str(&mut out, text);
            crate::msgpack::write_array(&mut out, exc.orths.len() as u32);
            for (i, orth) in exc.orths.iter().enumerate() {
                let norm = exc.norms.get(i).and_then(|n| n.as_ref());
                match norm {
                    Some(norm) => {
                        crate::msgpack::write_map(&mut out, 2);
                        crate::msgpack::write_str(&mut out, "ORTH");
                        crate::msgpack::write_str(&mut out, orth);
                        crate::msgpack::write_str(&mut out, "NORM");
                        crate::msgpack::write_str(&mut out, norm);
                    }
                    None => {
                        crate::msgpack::write_map(&mut out, 1);
                        crate::msgpack::write_str(&mut out, "ORTH");
                        crate::msgpack::write_str(&mut out, orth);
                    }
                }
            }
        }
        crate::msgpack::write_str(&mut out, SERIALIZED_KEYS[6]);
        crate::msgpack::write_bool(&mut out, self.faster_heuristics);
        Ok(out)
    }
}

/// Parse one exception entry from a serialized blob: an array of maps, each
/// with ORTH (str key "ORTH" or int attr id 65) and optionally NORM
/// ("NORM" or 67). Validation mirrors add_special_case (Errors.E997).
fn parse_exception_specs(text: &str, specs: &crate::msgpack::Value) -> Result<Exception> {
    let arr = specs
        .as_array()
        .ok_or_else(|| Error::Msgpack(format!("exceptions[{text:?}]: expected array")))?;
    let mut orths = Vec::with_capacity(arr.len());
    let mut norms = Vec::with_capacity(arr.len());
    for spec in arr {
        let map = spec
            .as_map()
            .ok_or_else(|| Error::Msgpack(format!("exceptions[{text:?}]: expected spec maps")))?;
        let mut orth: Option<String> = None;
        let mut norm: Option<String> = None;
        for (k, v) in map {
            let attr: (&str, &crate::msgpack::Value) = match (k.as_str_value(), k.as_int()) {
                (Some("ORTH"), _) | (None, Some(ATTR_ORTH)) => ("ORTH", v),
                (Some("NORM"), _) | (None, Some(ATTR_NORM)) => ("NORM", v),
                (Some(other), _) => {
                    return Err(Error::InvalidRule(format!(
                        "exception {text:?}: unsupported attr {other:?} (only ORTH/NORM are allowed, see Errors.E1005)"
                    )));
                }
                (None, Some(other)) => {
                    return Err(Error::InvalidRule(format!(
                        "exception {text:?}: unsupported attr id {other} (only ORTH/NORM are allowed, see Errors.E1005)"
                    )));
                }
                (None, None) => {
                    return Err(Error::Msgpack(format!(
                        "exception {text:?}: attr key must be a string or int"
                    )));
                }
            };
            let value = attr.1.as_str_value().ok_or_else(|| {
                Error::Msgpack(format!("exception {text:?}: attr values must be strings"))
            })?;
            match attr.0 {
                "ORTH" => orth = Some(value.to_string()),
                _ => norm = Some(value.to_string()),
            }
        }
        let orth = orth
            .ok_or_else(|| Error::Msgpack(format!("exception {text:?}: spec missing ORTH")))?;
        orths.push(orth);
        norms.push(norm);
    }
    let exc = Exception {
        text: text.to_string(),
        orths,
        norms,
        flags: Vec::new(),
    };
    exc.validate()?;
    Ok(exc)
}

/// Minimal msgpack reader/writer for the tokenizer blob. Only the subset of
/// msgpack spaCy writes with srsly.msgpack is handled: str, bin, nil, bool,
/// ints, arrays and maps.
pub mod msgpack {
    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Nil,
        Bool(bool),
        Int(i64),
        Str(String),
        Bin(Vec<u8>),
        Array(Vec<Value>),
        Map(Vec<(Value, Value)>),
    }

    impl Value {
        pub fn as_str_value(&self) -> Option<&str> {
            match self {
                Value::Str(s) => Some(s),
                Value::Bin(b) => std::str::from_utf8(b).ok(),
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Value::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub fn as_int(&self) -> Option<i64> {
            match self {
                Value::Int(i) => Some(*i),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Value::Array(a) => Some(a),
                _ => None,
            }
        }

        pub fn as_map(&self) -> Option<&[(Value, Value)]> {
            match self {
                Value::Map(m) => Some(m),
                _ => None,
            }
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Value, String> {
        let mut pos = 0usize;
        let v = read_value(bytes, &mut pos)?;
        if pos != bytes.len() {
            return Err(format!(
                "trailing bytes after msgpack value ({})",
                bytes.len() - pos
            ));
        }
        Ok(v)
    }

    fn read_value(bytes: &[u8], pos: &mut usize) -> Result<Value, String> {
        let marker = take(bytes, pos, 1)?[0];
        Ok(match marker {
            0xc0 => Value::Nil,
            0xc2 => Value::Bool(false),
            0xc3 => Value::Bool(true),
            0x00..=0x7f => Value::Int(marker as i64),
            0xe0..=0xff => Value::Int(marker as i8 as i64),
            0xcc => Value::Int(take(bytes, pos, 1)?[0] as i64),
            0xcd => {
                let b = take(bytes, pos, 2)?;
                Value::Int(u16::from_be_bytes([b[0], b[1]]) as i64)
            }
            0xce => {
                let b = take(bytes, pos, 4)?;
                Value::Int(u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64)
            }
            0xcf => {
                let b = take(bytes, pos, 8)?;
                let v = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                Value::Int(i64::try_from(v).map_err(|_| "u64 out of range".to_string())?)
            }
            0xd0 => {
                let b = take(bytes, pos, 1)?;
                Value::Int(b[0] as i8 as i64)
            }
            0xd1 => {
                let b = take(bytes, pos, 2)?;
                Value::Int(i16::from_be_bytes([b[0], b[1]]) as i64)
            }
            0xd2 => {
                let b = take(bytes, pos, 4)?;
                Value::Int(i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64)
            }
            0xd3 => {
                let b = take(bytes, pos, 8)?;
                Value::Int(i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            }
            0xa0..=0xbf => {
                let len = (marker & 0x1f) as usize;
                Value::Str(read_str_bytes(bytes, pos, len)?)
            }
            0xd9 => {
                let len = take(bytes, pos, 1)?[0] as usize;
                Value::Str(read_str_bytes(bytes, pos, len)?)
            }
            0xda => {
                let b = take(bytes, pos, 2)?;
                Value::Str(read_str_bytes(bytes, pos, u16::from_be_bytes([b[0], b[1]]) as usize)?)
            }
            0xdb => {
                let b = take(bytes, pos, 4)?;
                Value::Str(read_str_bytes(
                    bytes,
                    pos,
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize,
                )?)
            }
            0xc4 => {
                let len = take(bytes, pos, 1)?[0] as usize;
                Value::Bin(take(bytes, pos, len)?.to_vec())
            }
            0xc5 => {
                let b = take(bytes, pos, 2)?;
                Value::Bin(take(bytes, pos, u16::from_be_bytes([b[0], b[1]]) as usize)?.to_vec())
            }
            0xc6 => {
                let b = take(bytes, pos, 4)?;
                Value::Bin(take(
                    bytes,
                    pos,
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize,
                )?
                .to_vec())
            }
            0x90..=0x9f => read_array(bytes, pos, (marker & 0x0f) as usize)?,
            0xdc => {
                let b = take(bytes, pos, 2)?;
                read_array(bytes, pos, u16::from_be_bytes([b[0], b[1]]) as usize)?
            }
            0xdd => {
                let b = take(bytes, pos, 4)?;
                read_array(bytes, pos, u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)?
            }
            0x80..=0x8f => read_map(bytes, pos, (marker & 0x0f) as usize)?,
            0xde => {
                let b = take(bytes, pos, 2)?;
                read_map(bytes, pos, u16::from_be_bytes([b[0], b[1]]) as usize)?
            }
            0xdf => {
                let b = take(bytes, pos, 4)?;
                read_map(bytes, pos, u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)?
            }
            other => {
                return Err(format!(
                    "unsupported msgpack marker 0x{other:02x} (ext/timestamp/float not used by spaCy tokenizer blobs)"
                ));
            }
        })
    }

    fn read_array(bytes: &[u8], pos: &mut usize, len: usize) -> Result<Value, String> {
        let mut items = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            items.push(read_value(bytes, pos)?);
        }
        Ok(Value::Array(items))
    }

    fn read_map(bytes: &[u8], pos: &mut usize, len: usize) -> Result<Value, String> {
        let mut entries = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            let k = read_value(bytes, pos)?;
            let v = read_value(bytes, pos)?;
            entries.push((k, v));
        }
        Ok(Value::Map(entries))
    }

    fn read_str_bytes(bytes: &[u8], pos: &mut usize, len: usize) -> Result<String, String> {
        let raw = take(bytes, pos, len)?;
        String::from_utf8(raw.to_vec()).map_err(|_| "invalid utf8 in msgpack string".to_string())
    }

    fn take<'a>(bytes: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
        if *pos + len > bytes.len() {
            return Err("msgpack value truncated".to_string());
        }
        let out = &bytes[*pos..*pos + len];
        *pos += len;
        Ok(out)
    }

    // -- encoding (minimal-width encodings, msgpack str/bin families only) --

    pub fn write_nil(out: &mut Vec<u8>) {
        out.push(0xc0);
    }

    pub fn write_bool(out: &mut Vec<u8>, b: bool) {
        out.push(if b { 0xc3 } else { 0xc2 });
    }

    pub fn write_map(out: &mut Vec<u8>, len: u32) {
        if len <= 15 {
            out.push(0x80 | len as u8);
        } else if len <= u16::MAX as u32 {
            out.push(0xde);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(0xdf);
            out.extend_from_slice(&len.to_be_bytes());
        }
    }

    pub fn write_array(out: &mut Vec<u8>, len: u32) {
        if len <= 15 {
            out.push(0x90 | len as u8);
        } else if len <= u16::MAX as u32 {
            out.push(0xdc);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(0xdd);
            out.extend_from_slice(&len.to_be_bytes());
        }
    }

    pub fn write_str(out: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len();
        if len <= 31 {
            out.push(0xa0 | len as u8);
        } else if len <= u8::MAX as usize {
            out.push(0xd9);
            out.push(len as u8);
        } else if len <= u16::MAX as usize {
            out.push(0xda);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(0xdb);
            out.extend_from_slice(&(len as u32).to_be_bytes());
        }
        out.extend_from_slice(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn en_tokenizer() -> Tokenizer {
        Tokenizer::new(spacy_core::Vocab::new(), en::rules())
    }

    #[test]
    fn py_isspace_matches_python() {
        // Python str.isspace() is true for \x1c-\x1f, unlike Rust
        // char::is_whitespace.
        for c in ['\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}'] {
            assert!(py_isspace(c));
            assert!(!c.is_whitespace());
        }
        for c in ['\t', '\n', '\u{b}', '\u{c}', '\r', ' ', '\u{85}', '\u{a0}', '\u{3000}'] {
            assert!(py_isspace(c));
            assert!(c.is_whitespace());
        }
        assert!(!py_isspace('\u{200d}'));
        assert!(!py_isspace('a'));
    }

    #[test]
    fn whitespace_runs_and_specials() {
        let tok = en_tokenizer();
        let (w, s) = tok.tokenize_words_spaces("a  b");
        assert_eq!(w, ["a", " ", "b"]);
        assert_eq!(s, [true, false, false]);
        let (w, s) = tok.tokenize_words_spaces(" a");
        assert_eq!(w, [" ", "a"]);
        assert_eq!(s, [false, false]);
        let (w, s) = tok.tokenize_words_spaces("a ");
        assert_eq!(w, ["a"]);
        assert_eq!(s, [true]);
        let (w, s) = tok.tokenize_words_spaces("a\t");
        assert_eq!(w, ["a", "\t"]);
        assert_eq!(s, [false, false]);
        let (w, s) = tok.tokenize_words_spaces("");
        assert!(w.is_empty() && s.is_empty());
        let (w, s) = tok.tokenize_words_spaces(" ");
        assert_eq!(w, [" "]);
        assert_eq!(s, [false]);
    }

    #[test]
    fn exceptions_and_affixes() {
        let tok = en_tokenizer();
        let (w, _) = tok.tokenize_words_spaces("don't stop");
        assert_eq!(w, ["do", "n't", "stop"]);
        let (w, _) = tok.tokenize_words_spaces("don’t stop");
        assert_eq!(w, ["do", "n’t", "stop"]);
        // multi-orth exception key
        let (w, _) = tok.tokenize_words_spaces("3a.m.");
        assert_eq!(w, ["3", "a.m."]);
        // exception revealed by stripping a suffix (minus_suf short-circuit)
        let (w, _) = tok.tokenize_words_spaces("don't.");
        assert_eq!(w, ["do", "n't", "."]);
        // exception revealed by stripping a prefix
        let (w, _) = tok.tokenize_words_spaces("(a.m.");
        assert_eq!(w, ["(", "a.m."]);
        // no exception: affix split + suffix
        let (w, _) = tok.tokenize_words_spaces("e.g. i.e. etc.");
        assert_eq!(w, ["e.g.", "i.e.", "etc", "."]);
        // "U.S.A." has no matching suffix (lookbehind needs [au][au] before $)
        let (w, _) = tok.tokenize_words_spaces("U.S.A.");
        assert_eq!(w, ["U.S.A."]);
        // infix split, both sides
        let (w, _) = tok.tokenize_words_spaces("dyn-o-mite-dave");
        assert_eq!(w, ["dyn", "-", "o", "-", "mite", "-", "dave"]);
        // url_match: full chunk matches the URL pattern
        let (w, _) = tok.tokenize_words_spaces("see https://example.com/x today");
        assert_eq!(w, ["see", "https://example.com/x", "today"]);
    }
}
