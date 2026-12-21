//! Differential tests: the Rust tokenizer must reproduce spaCy v3.8.21's
//! English tokenizer exactly (words + spaces), fixture by fixture. The
//! fixtures were generated with the venv Python (`nlp.tokenizer(text)`,
//! words = token.text, spaces = bool(token.whitespace_)) — see
//! scratch/tokenizer/gen_fixtures.py in the repo root workspace.

use spacy_tokenizer::{en, Exception, Tokenizer};

const CASES: &str = include_str!("fixtures/tokenizer_cases.jsonl");
const COMPOSED: &str = include_str!("fixtures/composed_patterns.json");
const MODEL_BLOB: &[u8] = include_bytes!("fixtures/en_core_web_sm_tokenizer.msgpack");

fn en_tokenizer() -> Tokenizer {
    Tokenizer::new(spacy_core::Vocab::new(), en::rules())
}

fn join(pieces: &[String], anchor: &str, anchor_at_start: bool) -> String {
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
}

#[test]
fn composed_patterns_match_python() {
    let composed: serde_json::Value = serde_json::from_str(COMPOSED).unwrap();
    let rules = en::rules();
    assert_eq!(
        join(&rules.prefixes, "^", true),
        composed["prefix"].as_str().unwrap(),
        "composed prefix regex diverges from util.compile_prefix_regex"
    );
    assert_eq!(
        join(&rules.suffixes, "$", false),
        composed["suffix"].as_str().unwrap(),
        "composed suffix regex diverges from util.compile_suffix_regex"
    );
    assert_eq!(
        join(&rules.infixes, "", false),
        composed["infix"].as_str().unwrap(),
        "composed infix regex diverges from util.compile_infix_regex"
    );
    assert_eq!(
        rules.url_match.as_deref(),
        Some(composed["url"].as_str().unwrap()),
        "URL pattern diverges from (?u)+URL_PATTERN"
    );
}

/// The full differential corpus (713 texts, generated from spaCy 3.8.21).
#[test]
fn differential_corpus_matches_python() {
    let tok = en_tokenizer();
    let mut failures = 0;
    let mut total = 0;
    for line in CASES.lines() {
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
        total += 1;
        let (words, spaces) = tok.tokenize_words_spaces(text);
        if words != exp_words || spaces != exp_spaces {
            failures += 1;
            if failures <= 25 {
                eprintln!(
                    "MISMATCH #{failures}\n  text:            {text:?}\n  expected words:  {exp_words:?}\n  actual words:    {words:?}\n  expected spaces: {exp_spaces:?}\n  actual spaces:   {spaces:?}"
                );
            }
        }
    }
    assert_eq!(
        failures, 0,
        "differential corpus: {failures} mismatches out of {total} cases"
    );
    assert!(total >= 200, "expected >= 200 fixture cases, got {total}");
}

/// The tokenizer must build the Doc via `Doc::from_words_spaces`, and the
/// reconstructed doc text must equal the input (exception ORTHs concatenate
/// to the original chunk, whitespace runs are kept as tokens). Fused
/// exception NORM specs must land as doc.norms_override, so token.norm_()
/// matches Python for every token in the corpus.
#[test]
fn tokenize_builds_doc_matching_python() {
    let tok = en_tokenizer();
    for line in CASES.lines() {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let text = case["text"].as_str().unwrap();
        let doc = tok.tokenize(text);
        assert_eq!(doc.len(), case["words"].as_array().unwrap().len(), "token count for {text:?}");
        // words+spaces arrays round-trip to exactly the input text
        assert_eq!(doc.text(), text, "reconstructed text for {text:?}");
        for (i, w) in case["words"].as_array().unwrap().iter().enumerate() {
            assert_eq!(doc.word(i), w.as_str().unwrap(), "word {i} for {text:?}");
        }
        for (i, s) in case["spaces"].as_array().unwrap().iter().enumerate() {
            assert_eq!(doc.spaces[i], s.as_bool().unwrap(), "space {i} for {text:?}");
        }
        for (i, n) in case["norms"].as_array().unwrap().iter().enumerate() {
            let expected = n.as_str().unwrap();
            let actual = doc.token(i).norm_();
            assert_eq!(actual, expected, "norm {i} for {text:?}");
        }
    }
}

/// The fused-token NORM override from the BASE_EXCEPTIONS entry for U+00A0
/// (NORM "  ") must land on the Doc: set on the NBSP token, unset elsewhere,
/// and token.norm_() must match Python's output (integration report case
/// '\u00a0 tight\u00a0space').
#[test]
fn nbsp_fused_token_norm_override() {
    let tok = en_tokenizer();
    let doc = tok.tokenize("\u{00a0} tight\u{00a0}space");
    assert_eq!(doc.word(0), "\u{00a0} ");
    assert_eq!(doc.word(1), "tight");
    assert_eq!(doc.word(2), "\u{00a0}");
    assert_eq!(doc.word(3), "space");
    let two_spaces = doc.vocab.strings.add("  ");
    assert_eq!(doc.norms_override, [0, 0, two_spaces, 0]);
    assert_eq!(doc.token(0).norm_(), "\u{00a0} ");
    assert_eq!(doc.token(1).norm_(), "tight");
    assert_eq!(doc.token(2).norm_(), "  ");
    assert_eq!(doc.token(3).norm_(), "space");

    // the same wiring covers multi-orth exception NORMs ("don't" carries
    // NORM "do" on "do" and NORM "not" on "n't"; "y'all" NORM "you" on "y'")
    let doc = tok.tokenize("don't y'all");
    let do_norm = doc.vocab.strings.add("do");
    let not_norm = doc.vocab.strings.add("not");
    let you_norm = doc.vocab.strings.add("you");
    assert_eq!(doc.norms_override, [do_norm, not_norm, you_norm, 0]);
    assert_eq!(doc.token(0).norm_(), "do");
    assert_eq!(doc.token(1).norm_(), "not");
    assert_eq!(doc.token(2).norm_(), "you");
    assert_eq!(doc.token(3).norm_(), "all");

    // exceptions without NORM specs leave the override unset
    let doc = tok.tokenize("e.g. C++");
    assert_eq!(doc.norms_override, [0, 0]);
}

/// Loading the real en_core_web_sm-3.8.0 `tokenizer` blob must reproduce the
/// language-default tokenizer (the shipped model uses the same rules).
#[test]
fn from_serialized_model_blob() {
    let tok = Tokenizer::from_serialized(&spacy_core::Vocab::new(), MODEL_BLOB).unwrap();
    assert_eq!(tok.exceptions.len(), 1347);
    assert!(tok.faster_heuristics);
    assert!(tok.url_match.is_some());
    assert!(tok.token_match.is_none());
    // same behavior as the defaults-built tokenizer on a sample
    let defaults = en_tokenizer();
    for text in [
        "don't stop; it's 3p.m. — U.S.A. time!",
        "Visit https://example.com/x?q=1 now.",
        "a  b\t\tc\n\nd",
        "McDonald's, e.g. y'all'd've seen $3.14 in 1,000 places.",
    ] {
        assert_eq!(
            tok.tokenize_words_spaces(text),
            defaults.tokenize_words_spaces(text),
            "model blob tokenizer diverges for {text:?}"
        );
    }
}

/// to_serialized -> from_serialized round trip preserves behavior.
#[test]
fn serialization_round_trip() {
    let tok = en_tokenizer();
    let bytes = tok.to_serialized().unwrap();
    let reloaded = Tokenizer::from_serialized(&spacy_core::Vocab::new(), &bytes).unwrap();
    for line in CASES.lines().take(150) {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let text = case["text"].as_str().unwrap();
        assert_eq!(
            reloaded.tokenize_words_spaces(text),
            tok.tokenize_words_spaces(text),
            "round-trip divergence for {text:?}"
        );
    }
    // exception count and a spot-check of the NORM payload survive
    assert_eq!(reloaded.exceptions.len(), tok.exceptions.len());
    let exc = reloaded.exceptions.get("1a.m.").unwrap();
    assert_eq!(exc.orths, ["1", "a.m."]);
    assert_eq!(exc.norms[1].as_deref(), Some("a.m."));
}

/// Exceptions whose rule text contains a space go through the PhraseMatcher
/// stage; behavior must match Python's add_special_case + retokenize path
/// (verified against spaCy in scratch/tokenizer/probe_stage2.py).
#[test]
fn phrase_matcher_stage_with_space_exception() {
    let mut rules = en::rules();
    rules.exceptions.push(Exception {
        text: "New York".into(),
        orths: vec!["New".into(), " ".into(), "York".into()],
        norms: vec![None, None, None],
        flags: Vec::new(),
    });
    let tok = Tokenizer::new(spacy_core::Vocab::new(), rules);
    let (w, s) = tok.tokenize_words_spaces("New York");
    assert_eq!(w, ["New", " ", "York"]);
    assert_eq!(s, [false, false, false]);
    let (w, s) = tok.tokenize_words_spaces("go to New York now");
    assert_eq!(w, ["go", "to", "New", " ", "York", "now"]);
    assert_eq!(s, [true, true, false, false, true, false]);
    // no replacement when the span text doesn't equal the rule text
    let (w, s) = tok.tokenize_words_spaces("New  York");
    assert_eq!(w, ["New", " ", "York"]);
    assert_eq!(s, [true, false, false]);
    let (w, s) = tok.tokenize_words_spaces("NewYork");
    assert_eq!(w, ["NewYork"]);
    assert_eq!(s, [false]);
}

#[test]
fn stop_words_loaded() {
    let rules = en::rules();
    assert!(rules.stop_words.contains("the"));
    assert!(rules.stop_words.contains("n't"));
    assert_eq!(rules.stop_words.len(), 326);
    assert!(rules.filters.is_empty());
}
