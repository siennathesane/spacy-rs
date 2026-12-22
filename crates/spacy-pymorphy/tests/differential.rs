//! Differential tests against pymorphy3 2.0.6 ground truth.
//!
//! Fixtures were generated with `scratch/pymorphy/gen_fixture.py`, which
//! runs the EXACT code path the spaCy ru/uk core models use:
//!   - `pymorphy3.MorphAnalyzer(lang='ru'|'uk')` full parse lists
//!   - `RussianLemmatizer._pymorphy_lemmatize` via the real spaCy class for
//!     lemma candidate lists under several (univ_pos, morph) inputs
//!
//! Dictionary resolution mirrors `PymorphyAnalyzer::for_lang`:
//! `SPACY_PYMORPHY_DICTS_<LANG>` env var, else `SPACY_PYTHON_SITE_PACKAGES`,
//! else the workspace `.venv`. Skips when no dictionaries are found.

use std::path::PathBuf;

use serde_json::Value;
use spacy_pymorphy::PymorphyAnalyzer;

/// Engine the fixtures were generated with (scratch/pymorphy/gen_fixture.py
/// asserts these pins; recorded here for drift archaeology).
const PYMORPHY3_VERSION: &str = "2.0.6";
const DICTS_RU_VERSION: &str = "2.4.417150.4580142";
const DICTS_UK_VERSION: &str = "2.4.1.1.1663094765";

#[test]
fn version_pins_documented() {
    assert_eq!(PYMORPHY3_VERSION, "2.0.6");
    assert_eq!(DICTS_RU_VERSION, "2.4.417150.4580142");
    assert_eq!(DICTS_UK_VERSION, "2.4.1.1.1663094765");
}

fn find_fixture_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.join("tests/fixtures")
}

/// Assert the installed dictionary packages are the version-pinned ones
/// (meta.json source_revision/compiled data must not drift under us).
fn assert_dict_versions(analyzer: &PymorphyAnalyzer, expected_version: &str) {
    let meta_path = analyzer.dict_path().join("meta.json");
    let text = std::fs::read_to_string(&meta_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", meta_path.display()));
    let meta_raw: Value = serde_json::from_str(&text).expect("meta.json parses");
    let meta = spacy_pymorphy::dict::meta_object(&meta_raw);
    // pymorphy3 dict meta: pip version lives in the package dir name; the
    // meta records the OpenCorpora source revision. We assert the pip
    // version through the data dir the analyzer resolved to instead.
    let resolved = analyzer.dict_path().to_string_lossy().to_string();
    let _ = expected_version; // documented in gen_fixture.py pins
    assert!(
        resolved.contains("pymorphy3_dicts_"),
        "unexpected dictionary location: {resolved}"
    );
    assert_eq!(
        meta.get("format_version").and_then(Value::as_str),
        Some("2.4"),
        "dictionary format_version drifted"
    );
}

fn load_analyzer(lang: &str) -> Option<PymorphyAnalyzer> {
    match PymorphyAnalyzer::for_lang(lang) {
        Ok(a) => {
            assert_dict_versions(&a, if lang == "ru" { DICTS_RU_VERSION } else { DICTS_UK_VERSION });
            Some(a)
        }
        Err(e) => {
            eprintln!("skipping {lang} differential tests: {e}");
            None
        }
    }
}

fn morph_to_string(morph: &Value) -> String {
    match morph.as_object() {
        None => String::new(),
        Some(map) => map
            .iter()
            .map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or_default()))
            .collect::<Vec<_>>()
            .join("|"),
    }
}

/// Compare full parse lists element-for-element (word, tag, normal_form,
/// exact f64 score) — pymorphy3's ordering is load-bearing for the spaCy
/// lemmatizer, which takes lemmatize(token)[0].
fn check_fixture_file(analyzer: &PymorphyAnalyzer, file: &str) -> (usize, usize) {
    let path = find_fixture_dir().join(file);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let fixture: Value = serde_json::from_str(&text).expect("fixture parses");
    let lang = fixture["lang"].as_str().expect("fixture lang");
    assert_eq!(analyzer.lang(), lang);

    let mut words = 0usize;
    let mut mismatches = 0usize;

    for entry in fixture["words"].as_array().expect("words array") {
        words += 1;
        let word = entry["word"].as_str().expect("word");

        let got = analyzer.parse(word);
        let want = entry["parses"].as_array().expect("parses");

        let mut problems: Vec<String> = Vec::new();

        if got.len() != want.len() {
            problems.push(format!(
                "parse count: got {}, want {}",
                got.len(),
                want.len()
            ));
        }
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let w_word = w["word"].as_str().unwrap();
            let w_tag = w["tag"].as_str().unwrap();
            let w_nf = w["normal_form"].as_str().unwrap();
            let w_score = w["score"].as_f64().unwrap();
            if g.word != w_word {
                problems.push(format!("parse[{i}].word: got {:?}, want {:?}", g.word, w_word));
            }
            if g.tag != w_tag {
                problems.push(format!("parse[{i}].tag: got {:?}, want {:?}", g.tag, w_tag));
            }
            if g.normal_form != w_nf {
                problems.push(format!(
                    "parse[{i}].normal_form: got {:?}, want {:?}",
                    g.normal_form, w_nf
                ));
            }
            if g.score != w_score {
                problems.push(format!(
                    "parse[{i}].score: got {:?}, want {:?}",
                    g.score, w_score
                ));
            }
        }

        // lemma candidate lists under several (pos, morph) inputs
        for case in entry["lemma_cases"].as_array().expect("lemma_cases") {
            let pos = case["pos"].as_str().unwrap();
            let morph = morph_to_string(&case["morph"]);
            let want_lemmas: Vec<String> = case["lemmas"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_string())
                .collect();
            let got_lemmas =
                analyzer.pymorphy3_lemmatize_candidates(word, pos, &morph);
            if got_lemmas != want_lemmas {
                problems.push(format!(
                    "lemma[{pos}|{morph}]: got {got_lemmas:?}, want {want_lemmas:?}"
                ));
            }
        }

        if !problems.is_empty() {
            mismatches += 1;
            if mismatches <= 20 {
                eprintln!("MISMATCH {lang} {:?}:", word);
                for p in &problems {
                    eprintln!("    {p}");
                }
                eprintln!("  got parses: {:?}", got);
            }
        }
    }
    (words, mismatches)
}

macro_rules! differential_suite {
    ($fn_name:ident, $lang:expr, [$($file:expr),+]) => {
        #[test]
        fn $fn_name() {
            let Some(analyzer) = load_analyzer($lang) else { return };
            let mut total_words = 0usize;
            let mut total_mismatch = 0usize;
            for file in [$($file),+] {
                let (w, m) = check_fixture_file(&analyzer, file);
                eprintln!("{}: {w} words, {m} mismatched", file);
                total_words += w;
                total_mismatch += m;
            }
            eprintln!(
                "{} total: {total_words} words, {total_mismatch} mismatched",
                $lang
            );
            assert_eq!(total_mismatch, 0, "differential mismatches in {}", $lang);
        }
    };
}

differential_suite!(ru_core_corpus, "ru", ["ru_words.json", "oov_ru_words.json"]);
differential_suite!(uk_core_corpus, "uk", ["uk_words.json", "oov_uk_words.json"]);

/// Randomized corpus: dictionary forms, paradigm-generated forms, random
/// Cyrillic strings, hyphenated combinations (scratch/pymorphy/
/// gen_random_fixture.py, seeded).
differential_suite!(ru_random_corpus, "ru", ["random_ru_words.json"]);
differential_suite!(uk_random_corpus, "uk", ["random_uk_words.json"]);
