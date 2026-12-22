//! End-to-end differential against the REAL spaCy pipelines
//! (ru_core_news_sm-3.8.0 / uk_core_news_sm-3.8.0): Python runs the full
//! pipeline (senter disabled per config) and we dump per-token
//! (text, pos_, morph, lemma_). This test checks the exact computation the
//! pipeline lemmatizer performs — `lemmatize(token)[0]`, i.e. the first
//! candidate of `RussianLemmatizer._pymorphy_lemmatize` — against
//! `PymorphyAnalyzer::pymorphy3_lemmatize_candidates(text, pos, morph)[0]`.
//!
//! Note on `was_set`: with overwrite=False spaCy only lemmatizes tokens
//! whose lemma is unset; morphologizer-assigned POS/morph are always the
//! inputs, so the comparison is checked for every token regardless.

use serde_json::Value;
use spacy_pymorphy::PymorphyAnalyzer;

fn find_fixture_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn check(lang: &'static str, file: &str) {
    let analyzer = match PymorphyAnalyzer::for_lang(lang) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipping {lang} e2e test: {e}");
            return;
        }
    };
    let path = find_fixture_dir().join(file);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let fixture: Value = serde_json::from_str(&text).expect("fixture parses");
    assert_eq!(fixture["lang"].as_str(), Some(lang));

    let mut n = 0usize;
    let mut mismatches = 0usize;
    for token in fixture["tokens"].as_array().expect("tokens") {
        n += 1;
        let word = token["text"].as_str().unwrap();
        let pos = token["pos"].as_str().unwrap();
        let morph = token["morph"].as_str().unwrap();
        let want_lemma = token["lemma"].as_str().unwrap();

        let got = analyzer.pymorphy3_lemmatize_candidates(word, pos, morph);
        let got_lemma = got.first().cloned().unwrap_or_default();
        if got_lemma != want_lemma {
            mismatches += 1;
            if mismatches <= 20 {
                eprintln!(
                    "MISMATCH {lang} {word:?} pos={pos:?} morph={morph:?}: got {got_lemma:?} ({got:?}), want {want_lemma:?}"
                );
            }
        }
    }
    eprintln!("{file}: {n} tokens, {mismatches} mismatched lemmas");
    assert!(n >= 100, "expected >=100 tokens, got {n}");
    assert_eq!(mismatches, 0, "e2e lemma mismatches in {file}");
}

#[test]
fn e2e_ru_pipeline_lemmas() {
    check("ru", "e2e_ru_pipeline.json");
}

#[test]
fn e2e_uk_pipeline_lemmas() {
    check("uk", "e2e_uk_pipeline.json");
}
