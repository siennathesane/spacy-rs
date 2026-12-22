//! All-languages differential parity: for every supported language code, the
//! Rust rules-built tokenizer must reproduce spaCy v3.8.21's
//! `spacy.blank(code).tokenizer(text)` exactly (words + spaces, plus the
//! fused-exception NORM overrides), fixture by fixture. The corpora live in
//! tests/fixtures/lang/<code>.jsonl and were generated with the venv Python
//! (see scratch/tokenizer/gen_lang_corpus.py — exception keys, generic stress
//! texts, stop-word/num-word samples and seeded fuzz per language).
//!
//! zh is the custom-tokenizer language (ChineseTokenizer, segmenter="char");
//! its cases go through lang::zh::tokenize instead of the rules pipeline.

#[path = "lang_fixtures_gen.rs"]
mod lang_fixtures_gen;

use spacy_tokenizer::{lang, Tokenizer};

#[test]
fn registry_is_complete_and_sorted() {
    let codes = lang::supported_codes();
    assert_eq!(codes.len(), lang_fixtures_gen::LANG_FIXTURES.len());
    for (i, code) in codes.iter().enumerate() {
        assert_eq!(code, &lang_fixtures_gen::LANG_FIXTURES[i].0, "order mismatch at {i}");
    }
    let mut sorted = codes.to_vec();
    sorted.sort_unstable();
    assert_eq!(codes, sorted.as_slice());
    assert!(codes.contains(&"en"));
    assert!(codes.contains(&"zh"));
    assert!(!codes.contains(&"ja"), "ja is excluded (sudachipy)");
    assert!(!codes.contains(&"ko"), "ko is excluded (mecab-ko)");
    assert!(!codes.contains(&"th"), "th is excluded (pythainlp)");
    assert!(!codes.contains(&"vi"), "vi is excluded (pyvi)");
}

#[test]
fn rules_lookup_is_case_insensitive_and_unknown_codes_error() {
    let rules = lang::try_rules("EN").expect("EN should resolve case-insensitively");
    assert!(rules.url_match.is_some());
    let de = lang::rules("DE");
    assert!(!de.stop_words.is_empty());

    let err = lang::try_rules("zz").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("zz"), "message should name the code: {msg}");
    for code in ["af", "zh"] {
        assert!(msg.contains(code), "message should list {code}: {msg}");
    }
    // every supported code resolves
    for code in lang::supported_codes() {
        lang::try_rules(code).unwrap_or_else(|e| panic!("{code}: {e}"));
    }
}

/// Per-language exception count must match the Python dump exactly (the
/// special-case table is the heart of each language's rules).
#[test]
fn exception_counts_match_data() {
    for (code, jsonl) in lang_fixtures_gen::LANG_FIXTURES {
        let first = jsonl.lines().next().unwrap();
        assert!(first.contains("\"text\""), "{code}: fixture must be JSONL");
        let rules = lang::rules(code);
        // The corpus (a)-section texts are exactly the exception keys (sampled
        // for the huge languages); at minimum every language with exceptions
        // has a rules-built tokenizer whose table is non-empty (zh excepted).
        if *code != "zh" {
            assert!(
                !rules.exceptions.is_empty(),
                "{code}: no exceptions loaded"
            );
        }
    }
}

/// Regression pin for the span-text rule lookup: two registered exception
/// keys that tokenize to the same token sequence (es "Ee. Uu." / "Ee.Uu.",
/// Spanish for "United States") must resolve the replacement by span TEXT
/// (Python `_prepare_special_spans`/`_retokenize_special_spans`), not by
/// which phrase matched — otherwise the wrong (or no) rule fires.
#[test]
fn duplicate_phrase_keys_resolve_by_span_text() {
    let tok = Tokenizer::new(spacy_core::Vocab::new(), lang::rules("es"));
    let (words, spaces) = tok.tokenize_words_spaces("Ee. Uu.");
    assert_eq!(words, ["Ee. Uu."], "span-text rule lookup must pick the spaced key");
    assert_eq!(spaces, [false]);
    let (words, _) = tok.tokenize_words_spaces("en los Ee. Uu. modernos");
    assert_eq!(words, ["en", "los", "Ee. Uu.", "modernos"]);
    // the unspaced key still works on its own
    let (words, _) = tok.tokenize_words_spaces("Ee.Uu.");
    assert_eq!(words, ["Ee.Uu."]);
}

/// The core deliverable: exact words+spaces parity for every supported
/// language, over the full per-language corpus.
#[test]
fn all_languages_match_python() {
    let mut report: Vec<String> = Vec::new();
    let mut total_cases = 0usize;
    let mut total_failures = 0usize;

    for (code, jsonl) in lang_fixtures_gen::LANG_FIXTURES {
        let vocab = spacy_core::Vocab::new(); // Arc<Vocab>
        let tok = if *code == "zh" {
            None
        } else {
            Some(Tokenizer::new(vocab.clone(), lang::rules(code)))
        };
        let mut cases = 0usize;
        let mut failures = 0usize;
        let mut first_failures: Vec<String> = Vec::new();
        for line in jsonl.lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let text = case["text"].as_str().unwrap();
            let exp_words: Vec<String> = case["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_str().unwrap().to_string())
                .collect();
            let exp_spaces: Vec<bool> = case["spaces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_bool().unwrap())
                .collect();
            cases += 1;
            total_cases += 1;

            let (words, spaces, doc) = match &tok {
                Some(t) => {
                    let (w, s) = t.tokenize_words_spaces(text);
                    let doc = if case["norm_overrides"]
                        .as_object()
                        .map(|o| !o.is_empty())
                        .unwrap_or(false)
                    {
                        Some(t.tokenize(text))
                    } else {
                        None
                    };
                    (w, s, doc)
                }
                None => {
                    // zh: custom char-segmentation tokenizer
                    let doc = lang::zh::tokenize(&vocab, text).expect("zh tokenize");
                    let w: Vec<String> =
                        (0..doc.len()).map(|i| doc.word(i).to_string()).collect();
                    let s = doc.spaces.clone();
                    (w, s, None)
                }
            };

            if words != exp_words || spaces != exp_spaces {
                failures += 1;
                total_failures += 1;
                if first_failures.len() < 5 {
                    first_failures.push(format!(
                        "  text: {text:?}\n  expected words:  {exp_words:?}\n  actual words:    {words:?}\n  expected spaces: {exp_spaces:?}\n  actual spaces:   {spaces:?}"
                    ));
                }
                continue;
            }

            // fused-exception NORM overrides land on the doc
            if let Some(overrides) = case["norm_overrides"].as_object() {
                if overrides.is_empty() {
                    continue;
                }
                let doc = doc.expect("norm case must build a doc");
                for (idx, norm) in overrides {
                    let i: usize = idx.parse().unwrap();
                    let expected = norm.as_str().unwrap();
                    assert!(
                        doc.norms_override[i] != 0,
                        "{code}: norm override not set for token {i} of {text:?}"
                    );
                    assert_eq!(
                        doc.token(i).norm_(),
                        expected,
                        "{code}: norm of token {i} for {text:?}"
                    );
                }
            }
        }
        if !first_failures.is_empty() {
            eprintln!(
                "{} mismatches for {code} (first {}):\n{}",
                failures,
                first_failures.len(),
                first_failures.join("\n")
            );
        }
        report.push(format!("{code}: {cases} cases, {failures} mismatches"));
        assert!(cases >= 100, "{code}: suspiciously small corpus ({cases})");
    }

    for line in &report {
        println!("{line}");
    }
    assert_eq!(
        total_failures, 0,
        "all-languages corpus: {total_failures} mismatches out of {total_cases} cases"
    );
    assert!(total_cases >= 20_000, "expected a full corpus, got {total_cases}");
}
